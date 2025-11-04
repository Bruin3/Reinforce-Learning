from SumTree import SumTree
import numpy as np

class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.epsilon = 1e-6

    def push(self, transition, td_error):
        # 用 |TD误差| 作为优先级（加一点epsilon避免0）
        p = (np.abs(td_error) + self.epsilon) ** self.alpha
        self.tree.add(p, transition)

    def sample(self, batch_size, beta=0.4):
        batch = []
        idxs = []
        priorities = []
        segment = self.tree.total / batch_size
        for i in range(batch_size):
            s = np.random.uniform(segment * i, segment * (i + 1))
            idx, p, data = self.tree.get(s)
            batch.append(data)
            idxs.append(idx)
            priorities.append(p)
        # importance-sampling权重，校正采样偏差
        total = self.tree.total
        probs = np.array(priorities) / total
        weights = (self.tree.n_entries * probs) ** (-beta)
        weights /= weights.max()  # normalize
        return batch, idxs, weights

    def update(self, idx, td_error):
        p = (np.abs(td_error) + self.epsilon) ** self.alpha
        self.tree.update(idx, p)
    @property
    def n_entries(self):
        return self.tree.n_entries