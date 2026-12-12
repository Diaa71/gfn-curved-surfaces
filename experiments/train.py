import os
import random
import resource
import time

import hydra
import numpy as np
import torch
from gflownet.utils.batch import Batch
from gflownet.utils.common import gflownet_from_config
from omegaconf import open_dict


# the training loop of the library with a budget in computed rewards: the state of the run is saved when the
# count reaches each mark (0 is the untrained state), and the run ends at the last mark or after config.updates
@hydra.main(config_path="../lib/gflownet/config", config_name="train", version_base="1.1")
def main(config):
    out = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    with open_dict(config):
        config.logger.logdir.path = out
    random.seed(config.seed)
    np.random.seed(config.seed)

    # a folder that holds a run is only written to when that run is taken up again from its last saved state
    saved = []
    if os.path.exists(out + "/marks.txt"):
        saved = np.loadtxt(out + "/marks.txt", ndmin=2)[:, 0].astype(int).tolist()
    if saved or config.resume:
        assert saved and config.resume and config.start, "resume continues a run inside its own folder, and a folder that holds a run is only resumed"
        assert os.path.samefile(config.start, out + "/ckpts/%07d.ckpt" % saved[-1]), "resume starts from the last saved state of the run"

    # one stage of one seed has five random streams: the initial weights, forward actions, uniform end states,
    # draws from the bank, backward actions
    stage = ["whole", "A", "B"].index(config.proxy.scenario)
    seeds = np.random.SeedSequence([config.seed, stage]).generate_state(6, np.uint64).tolist()
    torch.manual_seed(seeds[0])
    gfn = gflownet_from_config(config)
    gfn.logZ.data[:] = 0
    gfn.rng_states = {}
    for name, seed in [("forward", seeds[1]), ("backward", seeds[4])]:
        torch.manual_seed(seed)
        gfn.rng_states[name] = torch.get_rng_state()
    gfn.uniform_rng, gfn.bank_rng = np.random.default_rng(seeds[2]), np.random.default_rng(seeds[3])
    proxy = gfn.proxy
    gfn.rng_states["search"] = torch.Generator().manual_seed(seeds[5]).get_state()
    step, seconds = 0, 0
    if config.start:
        state = torch.load(config.start)
        gfn.load_checkpoint(state)
        if config.resume:
            # the run goes on exactly where it stopped: bank, remembered rewards, counts and random streams
            step, seconds, gfn.actions, gfn.rng_states = state["step"], state["seconds"], state["actions"], state["torch"]
            gfn.bank.extend(state["bank"])
            proxy.memory, proxy.count = state["memory"], state["count"]
            gfn.uniform_rng.bit_generator.state, gfn.bank_rng.bit_generator.state = state["numpy"]
            if hasattr(gfn, "search_stats") and state.get("search_stats") is not None:
                gfn.search_stats = state["search_stats"]            

    started = time.time() - seconds
    for mark in config.marks:
        if mark in saved:
            continue
        # an update computes 100 rewards while the bank is empty and 75 afterwards
        # while step < config.updates and proxy.count["rewards"] + (75 if gfn.bank else 100) <= mark:
        #     step += 1
        #     gfn.it = step
        #     # the batch that is sampled has no reward attached, so it is merged into one that has
        #     batch = Batch(env=gfn.env, proxy=proxy, device=gfn.device, float_type=gfn.float)
        #     batch.merge(gfn.sample_batch(n_forward=50)[0])
        #     loss = gfn.loss.compute(batch, get_sublosses=True)["all"]
        while step < config.updates:
            remaining_rewards = mark - proxy.count["rewards"]
            baseline_cost = 75 if gfn.bank else 100
            if remaining_rewards < baseline_cost:
                break
            step += 1
            gfn.it = step
            batch = Batch(env=gfn.env, proxy=proxy, device=gfn.device, float_type=gfn.float)
            batch.merge(gfn.sample_batch(n_forward=50, reward_limit=mark)[0])
            loss = gfn.loss.compute(batch, get_sublosses=True)["all"]
            assert proxy.count["rewards"] <= mark, "Training exceeded the reward budget."
            loss.backward()
            gfn.opt.step()
            gfn.opt.zero_grad()
            if step % 100 == 0:
                with open(out + "/history.txt", "a") as f:
                    f.write("%d %d %.5f %.5f %.0f\n" % (step, proxy.count["rewards"], float(loss), float(gfn.logZ), time.time() - started))

        seconds = time.time() - started
        torch.save({"step": step, "forward": gfn.forward_policy.model.state_dict(), "backward": gfn.backward_policy.model.state_dict(),
                    "state_flow": None, "logZ": gfn.logZ.detach().clone(), "optimizer": gfn.opt.state_dict(),
                    "bank": list(gfn.bank), "memory": proxy.memory, "count": proxy.count, "actions": gfn.actions, "seconds": seconds,
                    "search_stats": getattr(gfn, "search_stats", None), "torch": gfn.rng_states, "numpy": [gfn.uniform_rng.bit_generator.state, gfn.bank_rng.bit_generator.state]},
                   out + "/ckpts/%07d.ckpt" % mark)
        # mark, updates, rewards, scores, projections, constraint answers, actions, seconds, log Z, peak memory in MB
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        with open(out + "/marks.txt", "a") as f:
            f.write("%d %d %d %d %d %d %d %.0f %.4f %.0f\n" % (mark, step, *proxy.count.values(), gfn.actions, seconds, float(gfn.logZ), peak_mb))
        if hasattr(gfn, "search_stats"):
            stats = gfn.search_stats
            valid = stats["valid_proposals"]
            improvement_rate = stats["improved"] / valid if valid else 0.0
            mean_displacement = stats["displacement_sum"] / valid if valid else 0.0
            stats_file = out + "/search_stats.tsv"
            write_header = not os.path.exists(stats_file)
            with open(stats_file, "a") as f:
                if write_header:
                    f.write("\t".join(["mark", "rewards", *stats.keys(), "improvement_rate", "mean_displacement"]) + "\n")
                f.write("\t".join(map(str, [mark, proxy.count["rewards"], *stats.values(), improvement_rate, mean_displacement])) + "\n")            
    gfn.logger.end()


if __name__ == "__main__":
    main()
