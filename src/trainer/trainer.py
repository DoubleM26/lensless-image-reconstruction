from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            if self.optimizer is not None:
                self.optimizer.zero_grad()

        outputs = self.model(**batch)
        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        if self.is_train and self.optimizer is not None:
            batch["loss"].backward()  # sum of all losses is always called loss
            self._clip_grad_norm()
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        # update metrics for each loss (in case of multiple losses)

        batch_size = batch["prediction"].shape[0]
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item(), n=batch_size)

        for met in metric_funcs:
            metrics.update(met.name, met(**batch), n=batch_size)
        return batch

    def _to_image(self, tensor):
        tensor = tensor.detach().float().cpu().clamp(0, 1)
        tensor = tensor.permute(1, 2, 0)
        return tensor.numpy() * 255

    def _is_log_images(self, batch_idx, mode):
        if self.writer is None:
            return False

        image_logging = self.config.trainer.get("image_logging", {})
        if not image_logging.get("enabled", False):
            return False

        if mode == "train":
            if not image_logging.get("train_enabled", False):
                return False
            every_n_steps = image_logging.get("train_every_n_steps", self.log_step)
            return every_n_steps > 0 and batch_idx % every_n_steps == 0

        if not image_logging.get("eval_enabled", True):
            return False
        every_n_epochs = image_logging.get("eval_every_n_epochs", 1)
        return self._current_epoch % every_n_epochs == 0

    def _log_images(self, batch_idx, batch):
        image_logging = self.config.trainer.get("image_logging", {})
        max_samples = image_logging.get("max_samples", 1)

        batch_size = batch["prediction"].shape[0]
        log_full = image_logging.get("log_full_reconstruction", False)

        for i in range(batch_size):
            ind = batch_idx * batch_size + i
            if ind >= max_samples:
                break

            name = f"{ind:03d}"
            self.writer.add_image(
                name + "_lensless",
                self._to_image(batch["lensless"][i]),
            )
            self.writer.add_image(
                name + "_lensed_roi",
                self._to_image(batch["lensed_roi"][i]),
            )
            self.writer.add_image(
                name + "_prediction_roi",
                self._to_image(batch["prediction"][i]),
            )
            if log_full and "reconstruction" in batch:
                self.writer.add_image(
                    name + "_reconstruction_full",
                    self._to_image(batch["reconstruction"][i]),
                )

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        if self._is_log_images(batch_idx, mode):
            self._log_images(batch_idx, batch)
