import numpy as np

if __name__ == "__main__":
    coverage_rewards = []
    with open("log.txt", "r") as f:
        lines = f.readlines()
        for line in lines:
            if "coverage_reward=" in line:
                coverage_reward = float(line.split("total_rewards=[")[1].split(" ")[0])
                # print(coverage_reward)
                coverage_rewards.append(coverage_reward)

    coverage_rewards = np.array(coverage_rewards)

    print(np.cumsum(coverage_rewards), np.argwhere(np.cumsum(coverage_rewards) > 0)[0], np.argwhere(coverage_rewards > 0)[0])
    