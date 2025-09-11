## metrics/utils/rise_utils.py

import numpy as np
import torch


class CausalMetric:
    def __init__(self, model, mode: str, step: int, substrate_fn):
        """
        Deletion/Insertion metric.
        Args:
            model: model under evaluation
            mode: 'del' or 'ins'
            step: number of pixels modified per iteration
            substrate_fn: function mapping old pixels to baseline values
        """
        assert mode in ["del", "ins"]
        self.model = model
        self.mode = mode
        self.step = step
        self.substrate_fn = substrate_fn

    def evaluate(self, img_batch, exp_batch, batch_size: int):
        """
        Evaluate metric over a batch of images.
        Args:
            img_batch: tensor of images
            exp_batch: numpy array of explanations
            batch_size: batch size
        Returns:
            scores: numpy array of model confidences at each step
        """
        n_samples = img_batch.shape[0]
        predictions = self.model(img_batch.cuda(), softmax=True).detach().cpu().numpy()
        top = np.argmax(predictions, -1)

        hw = exp_batch.shape[1] * exp_batch.shape[2]
        n_steps = (hw + self.step - 1) // self.step
        scores = np.empty((n_steps + 1, n_samples))
        salient_order = np.argsort(-exp_batch.reshape(n_samples, -1), axis=1)

        if self.mode == "del":
            start = img_batch.clone()
            finish = self.substrate_fn(img_batch)
        else:
            start = self.substrate_fn(img_batch)
            finish = img_batch.clone()

        for i in range(n_steps + 1):
            preds = self.model(start.cuda(), softmax=True).detach().cpu().numpy()
            preds = preds[np.arange(n_samples), top]
            scores[i] = preds

            if i < n_steps:
                coords = salient_order[:, self.step * i: self.step * (i + 1)]
                row_idx, col_idx = np.unravel_index(coords, exp_batch.shape[1:])
                for b in range(n_samples):
                    ri, ci = row_idx[b], col_idx[b]
                    start[b, :, ri, ci] = finish[b, :, ri, ci]

        return scores
