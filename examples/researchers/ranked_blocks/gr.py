"""Reviewed gr blocks from the ranked memory study. Keep source text stable."""

from ..reserve import ReviewedBlock

BLOCKS = {
    "discovery.gr.comeback": (
        ReviewedBlock(
            card="pointer",
            name="browse_query_probit_pointer",
            description=(
                "Use the last group as a query over earlier visits. Learn the relative "
                "contributions of dwell and query agreement. Integrate the chance each "
                "visit beats all others under Gaussian score noise, then sum that "
                "attention by item and mix with a uniform catalog floor."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(2, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.ones_(self.readout.bias)
        self.log_focus = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
        anchor = groups[:, -1:]
        groups, slots = groups[:, :-1], slots[:, :-1]
        match = (groups * anchor).sum(-1)
        features = torch.stack((dwell[:, :-1], match * groups.size(-1) ** 0.5), -1)
        scores = self.readout(features)

        # Learn the scoring direction separately from attention sharpness.
        length = (self.readout.weight.square().sum(-1) + 0.01).sqrt()
        scale = 2.0 * (4.0 * self.log_focus).exp() / length
        gap = (scores.amax(1, keepdim=True) - scores) * scale

        # Integrate the density of each visit's utility times the probability
        # that every other utility is smaller, on a shared Gaussian grid.
        grid = torch.linspace(-4, 4, 17, device=x.device, dtype=x.dtype)
        z = gap.unsqueeze(-1) + grid
        log_cdf = (0.5 * torch.erfc(-z / (2.0 ** 0.5))).log()
        log_density = -0.5 * z.square() + (log_cdf.sum(1, keepdim=True) - log_cdf)
        attention = log_density.logsumexp(-1).softmax(1)
        mass = torch.bmm(groups.transpose(1, 2), slots * attention)

        # A shared catalog floor competes with the pooled pointer mass.
        mass = mass.flatten(1).clamp_min(0)
        odds = self.readout.bias.pow(4).mean() * attention.size(1)
        return torch.log1p(mass * mass.size(1) * odds)
""",
        ),
    ),
    "discovery.gr.coupled-signals": (
        ReviewedBlock(
            card="pointer",
            name="engagement_probit_pointer",
            description=(
                "Give each visit a learnable score on the signal product, mean and signed "
                "half-difference. Convert the probability of beating all other visits "
                "under Gaussian utility noise into position attention. Pool repeated item "
                "probabilities and include a uniform background."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(3, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.ones_(self.readout.bias)
        self.log_focus = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
        agreement = dwell * rating
        level = 0.5 * (dwell + rating)
        imbalance = 0.5 * (dwell - rating)
        features = torch.stack((agreement, level, imbalance), -1)
        scores = self.readout(features)

        # Learn the scoring direction separately from attention sharpness.
        length = (self.readout.weight.square().sum(-1) + 0.01).sqrt()
        scale = 2.0 * (4.0 * self.log_focus).exp() / length
        gap = (scores.amax(1, keepdim=True) - scores) * scale

        # Integrate the density of each visit's utility times the probability
        # that every other utility is smaller, on a shared Gaussian grid.
        grid = torch.linspace(-4, 4, 17, device=x.device, dtype=x.dtype)
        z = gap.unsqueeze(-1) + grid
        log_cdf = (0.5 * torch.erfc(-z / (2.0 ** 0.5))).log()
        log_density = -0.5 * z.square() + (log_cdf.sum(1, keepdim=True) - log_cdf)
        attention = log_density.logsumexp(-1).softmax(1)
        mass = torch.bmm(groups.transpose(1, 2), slots * attention)

        # A shared catalog floor competes with the pooled pointer mass.
        mass = mass.flatten(1).clamp_min(0)
        odds = self.readout.bias.pow(4).mean() * attention.size(1)
        return torch.log1p(mass * mass.size(1) * odds)
""",
        ),
    ),
    "discovery.gr.follow-through": (
        ReviewedBlock(
            card="pointer",
            name="transition_probit_pointer",
            description=(
                "Bind preceding dwell to current satisfaction at each destination, using "
                "a neutral predecessor for the first page. Let the learned two-coordinate "
                "score compete with all destinations under Gaussian noise. Sum the "
                "resulting position attention into destination items with a shared "
                "catalog floor."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(2, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.ones_(self.readout.bias)
        self.log_focus = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
        prior = torch.cat((torch.zeros_like(dwell[:, :1]), dwell[:, :-1]), 1)
        features = torch.stack((prior, rating), -1)
        scores = self.readout(features)

        # Learn the scoring direction separately from attention sharpness.
        length = (self.readout.weight.square().sum(-1) + 0.01).sqrt()
        scale = 2.0 * (4.0 * self.log_focus).exp() / length
        gap = (scores.amax(1, keepdim=True) - scores) * scale

        # Integrate the density of each visit's utility times the probability
        # that every other utility is smaller, on a shared Gaussian grid.
        grid = torch.linspace(-4, 4, 17, device=x.device, dtype=x.dtype)
        z = gap.unsqueeze(-1) + grid
        log_cdf = (0.5 * torch.erfc(-z / (2.0 ** 0.5))).log()
        log_density = -0.5 * z.square() + (log_cdf.sum(1, keepdim=True) - log_cdf)
        attention = log_density.logsumexp(-1).softmax(1)
        mass = torch.bmm(groups.transpose(1, 2), slots * attention)

        # A shared catalog floor competes with the pooled pointer mass.
        mass = mass.flatten(1).clamp_min(0)
        odds = self.readout.bias.pow(4).mean() * attention.size(1)
        return torch.log1p(mass * mass.size(1) * odds)
""",
        ),
    ),
    "discovery.gr.intent-blend": (
        ReviewedBlock(
            card="pointer",
            name="ordinal_dual_pointer",
            description=(
                "Use two Gaussian competition pointers, one over satisfaction for groups "
                "and one over dwell for slots. Each learns its own mix of signal "
                "magnitude and signed pairwise win count and its own precision. Sum "
                "attention within each marginal, form their outer product, then add a "
                "uniform joint background."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(2, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.ones_(self.readout.bias)
        self.log_focus = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
        # Each marginal has an independent score for magnitude and order.
        values = torch.stack((rating, dwell), -1)
        wins = (values.unsqueeze(2) - values.unsqueeze(1)).sign().sum(2)
        order = wins / values.size(1) ** 0.5
        features = torch.stack((values, order), -1)
        scores = self.readout(features).diagonal(dim1=-2, dim2=-1)

        # Learn the scoring direction separately from attention sharpness.
        length = (self.readout.weight.square().sum(-1) + 0.01).sqrt()
        scale = 2.0 * (4.0 * self.log_focus).exp() / length
        gap = (scores.amax(1, keepdim=True) - scores) * scale

        # Integrate the density of each visit's utility times the probability
        # that every other utility is smaller, on a shared Gaussian grid.
        grid = torch.linspace(-4, 4, 17, device=x.device, dtype=x.dtype)
        z = gap.unsqueeze(-1) + grid
        log_cdf = (0.5 * torch.erfc(-z / (2.0 ** 0.5))).log()
        log_density = -0.5 * z.square() + (log_cdf.sum(1, keepdim=True) - log_cdf)
        attention = log_density.logsumexp(-1).softmax(1)
        category = torch.bmm(groups.transpose(1, 2), attention[..., :1])
        variant = torch.bmm(attention[..., 1:].transpose(1, 2), slots)
        mass = category * variant

        # A shared catalog floor competes with the pooled pointer mass.
        mass = mass.flatten(1).clamp_min(0)
        odds = self.readout.bias.pow(4).mean() * attention.size(1)
        return torch.log1p(mass * mass.size(1) * odds)
""",
        ),
    ),
    "discovery.gr.organic-click": (
        ReviewedBlock(
            card="pointer",
            name="exposure_contrast_probit_pointer",
            description=(
                "Align a standardized dwell-minus-exposure contrast and satisfaction with "
                "each visit. Learn a direction and precision, integrate Gaussian "
                "competition over the session and route the resulting attention to item "
                "pairs. A shared uniform floor admits unvisited items."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(2, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.ones_(self.readout.bias)
        self.log_focus = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
        contrast = (dwell - exposure) / (2.0 ** 0.5)
        features = torch.stack((contrast, rating), -1)
        scores = self.readout(features)

        # Learn the scoring direction separately from attention sharpness.
        length = (self.readout.weight.square().sum(-1) + 0.01).sqrt()
        scale = 2.0 * (4.0 * self.log_focus).exp() / length
        gap = (scores.amax(1, keepdim=True) - scores) * scale

        # Integrate the density of each visit's utility times the probability
        # that every other utility is smaller, on a shared Gaussian grid.
        grid = torch.linspace(-4, 4, 17, device=x.device, dtype=x.dtype)
        z = gap.unsqueeze(-1) + grid
        log_cdf = (0.5 * torch.erfc(-z / (2.0 ** 0.5))).log()
        log_density = -0.5 * z.square() + (log_cdf.sum(1, keepdim=True) - log_cdf)
        attention = log_density.logsumexp(-1).softmax(1)
        mass = torch.bmm(groups.transpose(1, 2), slots * attention)

        # A shared catalog floor competes with the pooled pointer mass.
        mass = mass.flatten(1).clamp_min(0)
        odds = self.readout.bias.pow(4).mean() * attention.size(1)
        return torch.log1p(mass * mass.size(1) * odds)
""",
        ),
    ),
    "discovery.gr.price-fit": (
        ReviewedBlock(
            card="pointer",
            name="elastic_price_probit_pointer",
            description=(
                "Learn one positive exponent for absolute centered price and a direction "
                "combining that distance with dwell. Gaussian competition yields "
                "attention over visits. Pool it for each item before adding the common "
                "catalog background."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(2, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.ones_(self.readout.bias)
        self.log_focus = nn.Parameter(torch.zeros(1))
        self.log_shape = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
        distance = price.abs().clamp_min(1e-5)
        cost = distance.pow(self.log_shape.exp())
        features = torch.stack((dwell, cost), -1)
        scores = self.readout(features)

        # Learn the scoring direction separately from attention sharpness.
        length = (self.readout.weight.square().sum(-1) + 0.01).sqrt()
        scale = 2.0 * (4.0 * self.log_focus).exp() / length
        gap = (scores.amax(1, keepdim=True) - scores) * scale

        # Integrate the density of each visit's utility times the probability
        # that every other utility is smaller, on a shared Gaussian grid.
        grid = torch.linspace(-4, 4, 17, device=x.device, dtype=x.dtype)
        z = gap.unsqueeze(-1) + grid
        log_cdf = (0.5 * torch.erfc(-z / (2.0 ** 0.5))).log()
        log_density = -0.5 * z.square() + (log_cdf.sum(1, keepdim=True) - log_cdf)
        attention = log_density.logsumexp(-1).softmax(1)
        mass = torch.bmm(groups.transpose(1, 2), slots * attention)

        # A shared catalog floor competes with the pooled pointer mass.
        mass = mass.flatten(1).clamp_min(0)
        odds = self.readout.bias.pow(4).mean() * attention.size(1)
        return torch.log1p(mass * mass.size(1) * odds)
""",
        ),
    ),
    "discovery.gr.return-window": (
        ReviewedBlock(
            card="pointer",
            name="age_competition_pointer",
            description=(
                "Attach standardized event age to satisfaction and learn one scoring "
                "direction. Integrate over a shared Gaussian grid to estimate the chance "
                "each visit beats all older and newer alternatives. Pool this attention "
                "by item and mix in a common catalog floor."
            ),
            source="""import torch
from torch import nn


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(2, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.ones_(self.readout.bias)
        self.log_focus = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), -1)
        dwell, rating, exposure, price = signals.unbind(-1)
        age = torch.arange(x.size(1), dtype=x.dtype, device=x.device).flip(0)
        age = ((age - age.mean()) / age.std()).expand_as(rating)
        features = torch.stack((rating, age), -1)
        scores = self.readout(features)

        # Learn the scoring direction separately from attention sharpness.
        length = (self.readout.weight.square().sum(-1) + 0.01).sqrt()
        scale = 2.0 * (4.0 * self.log_focus).exp() / length
        gap = (scores.amax(1, keepdim=True) - scores) * scale

        # Integrate the density of each visit's utility times the probability
        # that every other utility is smaller, on a shared Gaussian grid.
        grid = torch.linspace(-4, 4, 17, device=x.device, dtype=x.dtype)
        z = gap.unsqueeze(-1) + grid
        log_cdf = (0.5 * torch.erfc(-z / (2.0 ** 0.5))).log()
        log_density = -0.5 * z.square() + (log_cdf.sum(1, keepdim=True) - log_cdf)
        attention = log_density.logsumexp(-1).softmax(1)
        mass = torch.bmm(groups.transpose(1, 2), slots * attention)

        # A shared catalog floor competes with the pooled pointer mass.
        mass = mass.flatten(1).clamp_min(0)
        odds = self.readout.bias.pow(4).mean() * attention.size(1)
        return torch.log1p(mass * mass.size(1) * odds)
""",
        ),
    ),
}
