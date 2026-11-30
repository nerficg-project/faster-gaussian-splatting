"""FasterGS4D/Trainer.py"""

import torch

import Framework
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, apply_background_color
from Logging import Logger
from Methods.Base.GuiTrainer import GuiTrainer
from Methods.Base.utils import pre_training_callback, training_callback, post_training_callback
from Methods.FasterGS4D.Loss import FasterGS4DLoss
from Methods.FasterGS4D.utils import enable_expandable_segments, carve
from Optim.Samplers.DatasetSamplers import DatasetSampler, TemporalDatasetSampler
from Optim.Samplers.TorchLoader import get_batch_iterator, get_torch_dataloader


@Framework.Configurable.configure(
    NUM_ITERATIONS=30_000,
    BATCH_SIZE=1,
    BATCH_SAMPLING_MODE='random',  # 'random', 'distinct' (unique timestamps per batch), or 'stratified' (one per contiguous time range)
    DENSIFICATION_START_ITERATION=600,  # while official code states 500, densification actually starts at 600 there
    DENSIFICATION_END_ITERATION=14_900,  # while official code states 15000, densification actually stops at 14900 there
    DENSIFICATION_INTERVAL=100,
    DENSIFICATION_GRAD_THRESHOLD=0.0002,
    DENSIFICATION_PERCENT_DENSE=0.01,
    OPACITY_RESET_INTERVAL=3_000,
    EXTRA_OPACITY_RESET_ITERATION=500,
    MORTON_ORDERING_INTERVAL=5_000,  # lowering to 2500 or 1000 may improve performance when number of Gaussians is high
    MORTON_ORDERING_END_ITERATION=15_000,
    USE_RANDOM_BACKGROUND_COLOR=False,  # prevents the model from overfitting to the background color
    FIT_UNSEEN_CAMERA_PPISP=True,  # if True, PPISP is fitted to the test cameras unseen during training (e.g., N3DV cam00) for 5000 steps after training
    MIN_OPACITY_AFTER_TRAINING=1 / 255,
    RANDOM_INITIALIZATION=Framework.ConfigParameterList(
        FORCE=False,  # if True, the point cloud from the dataset will be ignored
        N_POINTS=100_000,  # number of random points to be sampled within the scene bounding box
        ENABLE_CARVING=True,  # removes points that are never in-frustum in any training view
        CARVING_IN_ALL_FRUSTUMS=False,  # removes points not in-frustum in all views
        CARVING_ENFORCE_ALPHA=False,  # removes points that project to a pixel with alpha=0 in any view where the point is in-frustum
    ),
    LOSS=Framework.ConfigParameterList(
        LAMBDA_L1=0.8,  # weight for the per-pixel L1 loss on the rgb image
        LAMBDA_DSSIM=0.2,  # weight for the DSSIM loss on the rgb image
    ),
    OPTIMIZER=Framework.ConfigParameterList(
        LEARNING_RATE_MEANS_INIT=0.00016,
        LEARNING_RATE_MEANS_FINAL=0.0000016,
        LEARNING_RATE_MEANS_MAX_STEPS=30_000,
        LEARNING_RATE_SH_COEFFICIENTS_0=0.0025,
        LEARNING_RATE_SH_COEFFICIENTS_REST=0.000125,  # 0.0025 / 20
        LEARNING_RATE_OPACITIES=0.05,
        LEARNING_RATE_SCALES=0.005,
        LEARNING_RATE_ROTATIONS=0.001,
    ),
)
class FasterGS4DTrainer(GuiTrainer):
    """Defines the trainer for the FasterGS4D variant."""

    def __init__(self, **kwargs) -> None:
        self.requires_empty_cache = True
        if not Framework.config.TRAINING.GUI.ACTIVATE:
            if enable_expandable_segments():
                self.requires_empty_cache = False
                Logger.log_info('using "expandable_segments:True" with the torch cuda memory allocator')
        super().__init__(**kwargs)
        self.train_sampler = None
        self.train_loader = None
        self.loss = None

    @pre_training_callback(priority=50)
    @torch.no_grad()
    def create_sampler(self, _, dataset: 'BaseDataset') -> None:
        """Creates the sampler and the batch iterator, a torch dataloader unless the data is preloaded."""
        if self.BATCH_SAMPLING_MODE == 'random':
            self.train_sampler = DatasetSampler(dataset=dataset.train(), random=True)
        else:
            self.train_sampler = TemporalDatasetSampler(dataset=dataset.train(), batch_size=self.BATCH_SIZE, mode=self.BATCH_SAMPLING_MODE)
        if self.DATA.PRELOADING_LEVEL == 0:
            self.train_loader = get_torch_dataloader(list(dataset.train()), self.train_sampler, self.DATA.FIELDS, self.BATCH_SIZE)
        else:
            self.train_loader = get_batch_iterator(self.train_sampler, dataset, self.BATCH_SIZE)

    @pre_training_callback(priority=40)
    @torch.no_grad()
    def setup_gaussians(self, _, dataset: 'BaseDataset') -> None:
        """Sets up the model."""
        dataset.train()
        camera_centers = torch.stack([view.position for view in dataset])
        radius = (1.1 * torch.max(torch.linalg.norm(camera_centers - torch.mean(camera_centers, dim=0), dim=1))).item()
        Logger.log_info(f'training cameras extent: {radius:.2f}')

        timestamps_iterator = (view.timestamp for view in dataset)
        min_timestamp = max_timestamp = next(timestamps_iterator)
        for timestamp in timestamps_iterator:
            if timestamp < min_timestamp:
                min_timestamp = timestamp
            elif timestamp > max_timestamp:
                max_timestamp = timestamp
        Logger.log_info(f'training temporal extent: {min_timestamp:.2f} to {max_timestamp:.2f}')

        if dataset.point_cloud is not None and not self.RANDOM_INITIALIZATION.FORCE:
            point_cloud = dataset.point_cloud
        else:
            samples = torch.rand((self.RANDOM_INITIALIZATION.N_POINTS, 3), dtype=torch.float32, device=Framework.config.GLOBAL.DEFAULT_DEVICE)
            positions = samples * dataset.bounding_box.size + dataset.bounding_box.min
            if self.RANDOM_INITIALIZATION.ENABLE_CARVING:
                positions = carve(positions, dataset, self.RANDOM_INITIALIZATION.CARVING_IN_ALL_FRUSTUMS, self.RANDOM_INITIALIZATION.CARVING_ENFORCE_ALPHA)
            point_cloud = BasicPointCloud(positions)
        self.model.gaussians.initialize_from_point_cloud(point_cloud, min_timestamp, max_timestamp)
        self.model.gaussians.training_setup(self, radius)
        self.model.gaussians.reset_densification_info()
        if self.model.ppisp is not None:
            self.model.ppisp.initialize(dataset, self.NUM_ITERATIONS)
        self.loss = FasterGS4DLoss(loss_config=self.LOSS, model=self.model)

    @training_callback(priority=110, start_iteration=1000, iteration_stride=1000)
    @torch.no_grad()
    def increase_sh_degree(self, *_) -> None:
        """Increase the number of used SH coefficients up to a maximum degree."""
        self.model.gaussians.increase_used_sh_degree()

    @training_callback(priority=100, start_iteration='DENSIFICATION_START_ITERATION', end_iteration='DENSIFICATION_END_ITERATION', iteration_stride='DENSIFICATION_INTERVAL')
    @torch.no_grad()
    def densify(self, iteration: int, _) -> None:
        """Apply densification."""
        self.model.gaussians.adaptive_density_control(self.DENSIFICATION_GRAD_THRESHOLD, 0.005, iteration > self.OPACITY_RESET_INTERVAL)
        if iteration < self.DENSIFICATION_END_ITERATION:
            self.model.gaussians.reset_densification_info()
        if self.requires_empty_cache:
            torch.cuda.empty_cache()

    @training_callback(priority=99, end_iteration='MORTON_ORDERING_END_ITERATION', iteration_stride='MORTON_ORDERING_INTERVAL')
    @torch.no_grad()
    def morton_ordering(self, *_) -> None:
        """Apply morton ordering to all Gaussian parameters and their optimizer states."""
        self.model.gaussians.apply_morton_ordering()

    @training_callback(priority=90, start_iteration='OPACITY_RESET_INTERVAL', end_iteration='DENSIFICATION_END_ITERATION', iteration_stride='OPACITY_RESET_INTERVAL')
    @torch.no_grad()
    def reset_opacities(self, *_) -> None:
        """Reset opacities."""
        self.model.gaussians.reset_opacities()

    @training_callback(priority=90, start_iteration='EXTRA_OPACITY_RESET_ITERATION', end_iteration='EXTRA_OPACITY_RESET_ITERATION')
    @torch.no_grad()
    def reset_opacities_extra(self, _, dataset: 'BaseDataset') -> None:
        """Reset opacities one additional time when using a white background."""
        # original implementation only supports black or white background, this is an attempt to make it work with any color
        if dataset.default_camera.background_color.sum() != 0.0:
            Logger.log_info('resetting opacities one additional time because using non-black background')
            self.model.gaussians.reset_opacities()

    @training_callback(priority=80)
    def training_iteration(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Performs a training step."""
        # init modes
        self.model.train()
        dataset.train()
        self.loss.train()
        # update learning rate
        self.model.gaussians.update_learning_rate(iteration + 1)

        new_densification_info = None
        if iteration < self.DENSIFICATION_END_ITERATION:
            new_densification_info = torch.zeros_like(self.model.gaussians.densification_info)

        for view in next(self.train_loader):
            # render
            bg_color = torch.rand_like(view.camera.background_color) if self.USE_RANDOM_BACKGROUND_COLOR else view.camera.background_color
            image, densification_info_single = self.renderer.render_image_training(
                view=view,
                update_densification_info=iteration < self.DENSIFICATION_END_ITERATION,
                bg_color=bg_color,
            )
            # calculate loss
            # compose gt with background color if needed  # FIXME: integrate into data model
            rgb_gt = view.rgb
            if (alpha_gt := view.alpha) is not None:
                rgb_gt = apply_background_color(rgb_gt, alpha_gt, bg_color)
            loss = self.loss(image, rgb_gt) / self.BATCH_SIZE
            # backward
            loss.backward()
            if new_densification_info is not None:
                new_densification_info += densification_info_single

        if new_densification_info is not None:
            batch_visibility_mask = new_densification_info[0] > 0
            new_densification_info[1][batch_visibility_mask] *= self.BATCH_SIZE / new_densification_info[0][batch_visibility_mask]
            new_densification_info[0].clamp_max_(1.0)
            self.model.gaussians._densification_info += new_densification_info

        # optimizer step
        self.model.gaussians.optimizer.step()
        self.model.gaussians.optimizer.zero_grad()
        if self.model.ppisp is not None:
            self.model.ppisp.step()

    @training_callback(active='WANDB.ACTIVATE', priority=10, iteration_stride='WANDB.INTERVAL')
    @torch.no_grad()
    def log_wandb(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Adds Gaussian count to default Weights & Biases logging."""
        Framework.wandb.log({
            '#Gaussians': self.model.gaussians.spatial_means.shape[0]
        }, step=iteration)
        # default logging
        super().log_wandb(iteration, dataset)

    @post_training_callback(priority=1000)
    @torch.no_grad()
    def finalize(self, _, dataset: 'BaseDataset') -> None:
        """Clean up after training."""
        n_gaussians = self.model.gaussians.training_cleanup(min_opacity=self.MIN_OPACITY_AFTER_TRAINING)
        Logger.log_info(f'final number of Gaussians: {n_gaussians:,}')
        with open(str(self.output_directory / 'n_gaussians.txt'), 'w') as n_gaussians_file:
            n_gaussians_file.write(
                f'Final number of Gaussians: {n_gaussians:,}\n\n'
                f'N_Gaussians:{n_gaussians}'
            )
        if self.model.ppisp is not None and self.model.ppisp.config.controller_distillation:
            with torch.enable_grad():
                self.model.train()
                dataset.train()
                self.loss.train()
                views = (view for batch in self.train_loader for view in batch)
                for _ in Logger.log_progress(range(self.model.ppisp.config.controller_training_steps), desc='distilling PPISP controller'):
                    # get random view
                    view = next(views)
                    # render
                    image = self.renderer.ppisp_controller_distillation(view=view)
                    # calculate loss
                    # compose gt with background color if needed  # FIXME: integrate into data model
                    rgb_gt = view.rgb
                    if (alpha_gt := view.alpha) is not None:
                        rgb_gt = apply_background_color(rgb_gt, alpha_gt, view.camera.background_color)
                    loss = self.loss(image, rgb_gt)
                    # backward
                    loss.backward()
                    # optimizer step
                    self.model.ppisp.step()
        if self.model.ppisp is not None and self.FIT_UNSEEN_CAMERA_PPISP and self.model.ppisp.add_cameras(dataset.test(), 5_000):
            Logger.log_warning(
                'fitting PPISP to the test cameras not seen during training with the scene frozen:\n'
                '\t-> test metrics measure actual reconstruction quality independent of camera settings\n'
                '\t-> comparisons (e.g., in papers) are only fair if baselines are evaluated the same way'
            )
            with torch.enable_grad():
                self.model.train()
                self.loss.train()
                self.loss.update_loss_weight('PPISP_REGULARIZATION', 0.0)  # explicitly added below isolating new params
                test_sampler = DatasetSampler(dataset=dataset.test(), random=True)
                if self.DATA.PRELOADING_LEVEL == 0:
                    test_loader = get_torch_dataloader(list(dataset.test()), test_sampler, ['rgb', 'alpha'], 1)
                else:
                    test_loader = get_batch_iterator(test_sampler, dataset, 1)
                for _ in Logger.log_progress(range(5_000), desc='fitting PPISP parameters of unseen cameras'):
                    # get random view
                    view = next(test_loader)[0]
                    # render
                    image = self.renderer.ppisp_controller_distillation(view=view)
                    # calculate loss
                    # compose gt with background color if needed  # FIXME: integrate into data model
                    rgb_gt = view.rgb
                    if (alpha_gt := view.alpha) is not None:
                        rgb_gt = apply_background_color(rgb_gt, alpha_gt, view.camera.background_color)
                    loss = self.loss(image, rgb_gt) + self.model.ppisp.get_regularization_loss_unseen()
                    # backward
                    loss.backward()
                    # optimizer step
                    self.model.ppisp.step()
        if self.model.ppisp is not None:
            self.model.ppisp.create_report(self.output_directory)
