"""SRJA: final independent censored-feedback joint automaton with a private local lease.

Only NumPy and Python's standard library are required. Default settings are the
validation-selected final settings. A lease is a private policy state and sends
no reservation messages. Missing ACKs never create packet outcomes.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
import numpy as np

@dataclass(frozen=True)
class Config:
    epsilon: float = 0.002
    learning_rate: float = 0.1
    fixed_share: float = 0
    ack_decay: float = 0.9999
    prior_success: float = 1.0
    prior_failure: float = 1.0
    failure_cost: float = 1.0
    sensing_cost: float = 0.01
    switch_cost: float = 0.05
    idle_cost: float = 0.02
    use_control_variate: bool = True

    def __post_init__(self) -> None:
        for key in ('epsilon', 'learning_rate', 'fixed_share', 'ack_decay', 'prior_success', 'prior_failure', 'failure_cost', 'sensing_cost', 'switch_cost', 'idle_cost'):
            if not isfinite(getattr(self, key)):
                raise ValueError(f'{key} must be finite')
        if not 0 < self.epsilon <= 1:
            raise ValueError('epsilon must be in (0,1]')
        if not 0 < self.learning_rate <= 1:
            raise ValueError('learning_rate must be in (0,1]')
        if not 0 <= self.fixed_share < 1 or not 0 < self.ack_decay <= 1:
            raise ValueError('Invalid share or decay')
        if min(self.prior_success, self.prior_failure) <= 0:
            raise ValueError('Both symmetric-or-asymmetric prior masses must be positive')
        if min(self.failure_cost, self.sensing_cost, self.switch_cost, self.idle_cost) < 0:
            raise ValueError('Costs must be nonnegative')

    @property
    def loss_scale(self) -> float:
        return 1 + self.failure_cost + self.sensing_cost + self.switch_cost + self.idle_cost

@dataclass(frozen=True)
class Observation:
    slot: int
    queue_length: int
    last_action: int
    last_ack: bool | None = None

@dataclass(frozen=True)
class Feedback:
    slot: int
    action: int
    sensed_busy: bool | None
    attempted: bool
    ack: bool | None

def known_costs(channels: int, last_action: int, config: Config, switch_applicable: bool=True) -> np.ndarray:
    """Numerators C_a known before sensing; switch includes entering/leaving idle."""
    physical = np.r_[0, np.arange(1, channels + 1), np.arange(1, channels + 1)]
    out = 1 + config.switch_cost * switch_applicable * (physical != last_action).astype(float)
    out[0] += config.idle_cost
    out[1:] += config.sensing_cost
    return out

def estimate_losses(distribution: np.ndarray, model_cost: np.ndarray, known: np.ndarray, primitive: int, sensed_busy: bool | None, ack: bool | None, config: Config) -> np.ndarray:
    """Return signed, unclipped unbiased estimates of the normalized losses.

    Encoding: 0 idle; 1..N send; N+1..2N sense only. A send after a busy sense
    contributes zero stochastic increment, without creating an ACK observation.
    The predictor and all propensities must be saved BEFORE this observation.
    """
    p = np.asarray(distribution, dtype=float)
    m = np.asarray(model_cost, dtype=float)
    c = np.asarray(known, dtype=float)
    n = len(m)
    if p.shape != (2 * n + 1,) or c.shape != p.shape or n < 1:
        raise ValueError('Mismatched dimensions')
    if not np.isfinite(p).all() or (p <= 0).any() or (not np.isclose(p.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError('Known strictly positive normalized propensities required')
    if not np.isfinite(m).all() or not np.isfinite(c).all():
        raise ValueError('Finite model and known costs required')
    if not 0 <= primitive < len(p):
        raise ValueError('Invalid primitive')
    out = c.copy()
    if primitive == 0:
        if sensed_busy is not None or ack is not None:
            raise ValueError('Physical idle has neither sensing nor ACK')
        return out / config.loss_scale
    if type(sensed_busy) is not bool:
        raise ValueError('Selected resource requires a Boolean sensor bit')
    send = primitive <= n
    if send and (not sensed_busy):
        if type(ack) is not bool:
            raise ValueError('An actual attempt requires a genuine Boolean ACK')
    elif ack is not None:
        raise ValueError('A non-attempt cannot contain an ACK')
    k = (primitive - 1) % n
    if not sensed_busy:
        q = p[1 + k] + p[1 + n + k]
        predictor = float(m[k]) if config.use_control_variate else 0.0
        out[1 + k] += predictor / q
        if send:
            value = config.failure_cost - (1 + config.failure_cost) * int(ack)
            out[1 + k] += (value - predictor) / p[1 + k]
    return out / config.loss_scale

class _JointController:
    """One independent learner, a single joint simplex, and genuine-ACK memory."""

    def __init__(self, channels: int, config: Config | None=None, seed: int=0) -> None:
        if type(channels) is not int or channels < 1:
            raise ValueError('channels must be a positive integer')
        self.channels = channels
        self.config = config or Config()
        self.rng = np.random.default_rng(seed)
        self.weights = np.full(2 * channels + 1, 1 / (2 * channels + 1))
        self.successes = np.zeros(channels)
        self.failures = np.zeros(channels)
        self.last_clock: int | None = None
        self.pending: dict | None = None
        self.last_loss_estimate: np.ndarray | None = None
        self.ack_observations = 0

    def distribution(self) -> np.ndarray:
        c = self.config
        return (1 - c.epsilon) * self.weights + c.epsilon / len(self.weights)

    def _age(self, slot: int) -> None:
        if self.last_clock is not None:
            if slot <= self.last_clock:
                raise ValueError('Decision clocks must strictly increase')
            factor = self.config.ack_decay ** (slot - self.last_clock)
            self.successes *= factor
            self.failures *= factor
        self.last_clock = slot

    def act(self, obs: Observation) -> tuple[int, bool]:
        if type(obs) is not Observation:
            raise TypeError('Only the local Observation record is accepted')
        if self.pending is not None:
            raise RuntimeError('Consume the previous feedback before the next decision')
        if type(obs.slot) is not int or obs.slot < 0 or type(obs.queue_length) is not int or (obs.queue_length < 0) or (not 0 <= obs.last_action <= self.channels):
            raise ValueError('Invalid local observation')
        self._age(obs.slot)
        c = self.config
        theta = (c.prior_success + self.successes) / (c.prior_success + c.prior_failure + self.successes + self.failures)
        model = c.failure_cost - (1 + c.failure_cost) * theta
        p = self.distribution()
        primitive = int(self.rng.choice(len(p), p=p)) if obs.queue_length > 0 else 0
        action = (primitive - 1) % self.channels + 1 if primitive else 0
        intent = 1 <= primitive <= self.channels
        self.pending = dict(slot=obs.slot, primitive=primitive, action=action, intent=intent, model=model.copy(), distribution=p.copy(), known=known_costs(self.channels, obs.last_action, c, obs.slot > 0), learn=obs.queue_length > 0)
        return (action, intent)

    def begin_evaluation(self, elapsed_slots: int, seed: int) -> None:
        """Rebase a training-relative clock; preserve the real unobserved gap.

        If training starts at 13 s and evaluation at 34 s, elapsed_slots=42000.
        Training ends at local slot 3999; the next decision at zero therefore
        discounts ACK memory by decay**38001. The policy simplex persists.
        """
        if self.pending is not None:
            raise RuntimeError('Cannot rebase with feedback pending')
        if type(elapsed_slots) is not int or elapsed_slots < 0 or (self.last_clock is not None and elapsed_slots <= self.last_clock):
            raise ValueError('Evaluation must follow the training clock')
        if self.last_clock is not None:
            self.last_clock -= elapsed_slots
        self.rng = np.random.default_rng(seed)

    def diagnostics(self) -> dict:
        return dict(joint_simplex=self.weights.tolist(), primitive_probabilities=self.distribution().tolist(), actual_ack_observations=self.ack_observations, ack_success_excess=self.successes.tolist(), ack_failure_excess=self.failures.tolist())

def gradient_estimate(weights, losses, epsilon):
    w = np.asarray(weights, dtype=float)
    losses = np.asarray(losses, dtype=float)
    if w.shape != losses.shape or not np.isfinite(losses).all():
        raise ValueError('Finite, dimension-matched loss estimates required')
    return (1 - epsilon) * w * (losses - np.dot(w, losses))

class SRJA(_JointController):

    def __init__(self, channels, config=None, seed=0, backoff_decay=32, busy_threshold=4, failure_threshold=2, lease=True, gradient=False):
        super().__init__(channels, config, seed)
        self.backoff_decay = backoff_decay
        self.busy_threshold = busy_threshold
        self.failure_threshold = failure_threshold
        self.lease_enabled = lease
        self.gradient_enabled = gradient
        self.lease_channel = None
        self.backoff_level = 0
        self.backoff_clock = 0
        self.busy_runs = np.zeros(channels, dtype=int)
        self.last_busy_clock = np.full(channels, -1000000000, dtype=int)
        self.lease_failures = 0
        self.lease_acquisitions = self.lease_releases = 0

    def distribution(self):
        c = self.config
        n = self.channels
        if self.lease_enabled and self.lease_channel is not None:
            base = np.zeros(2 * n + 1)
            base[1 + self.lease_channel] = 1
        else:
            beta = 2.0 ** (-self.backoff_level) if self.lease_enabled else 1.0
            base = self.weights.copy()
            base[1 + n:] += (1 - beta) * base[1:1 + n]
            base[1:1 + n] *= beta
        return (1 - c.epsilon) * base + c.epsilon / len(base)

    def act(self, obs):
        elapsed = max(0, obs.slot - self.backoff_clock)
        decays = elapsed // self.backoff_decay
        if decays:
            self.backoff_level = max(0, self.backoff_level - decays)
            self.backoff_clock += decays * self.backoff_decay
        result = super().act(obs)
        self.pending['lease_before'] = self.lease_channel if self.lease_enabled else None
        self.pending['backoff_before'] = self.backoff_level if self.lease_enabled else 0
        return result

    def update(self, fb: Feedback):
        if type(fb) is not Feedback:
            raise TypeError('Local Feedback required')
        if self.pending is None:
            raise RuntimeError('Decision required')
        state = self.pending
        if fb.slot != state['slot'] or fb.action != state['action']:
            raise ValueError('Mismatched feedback')
        if fb.attempted != bool(state['intent'] and fb.sensed_busy is False):
            raise ValueError('Attempt semantics changed')
        loss = estimate_losses(state['distribution'], state['model'], state['known'], state['primitive'], fb.sensed_busy, fb.ack, self.config)
        if state['learn'] and state['lease_before'] is None:
            c = self.config
            n = self.channels
            beta = 2.0 ** (-state['backoff_before'])
            transformed = loss.copy()
            transformed[1:1 + n] = beta * loss[1:1 + n] + (1 - beta) * loss[1 + n:]
            gradient = gradient_estimate(self.weights, transformed, c.epsilon) if self.gradient_enabled else transformed
            logits = np.log(np.maximum(self.weights, np.finfo(float).tiny)) - c.learning_rate * gradient
            logits -= logits.max()
            w = np.exp(logits)
            w /= w.sum()
            self.weights = (1 - c.fixed_share) * w + c.fixed_share / len(w)
            self.last_gradient = gradient.copy()
        self.last_loss_estimate = loss.copy()
        if fb.attempted:
            k = fb.action - 1
            self.successes[k] += int(fb.ack)
            self.failures[k] += 1 - int(fb.ack)
            self.ack_observations += 1
        if self.lease_enabled and fb.action:
            k = fb.action - 1
            if fb.sensed_busy:
                if fb.slot - self.last_busy_clock[k] > 8:
                    self.busy_runs[k] = 0
                self.busy_runs[k] += 1
                self.last_busy_clock[k] = fb.slot
            else:
                self.busy_runs[k] = 0
            if state['lease_before'] is None:
                if fb.attempted and fb.ack:
                    self.lease_channel = k
                    self.lease_failures = 0
                    self.backoff_level = 0
                    self.lease_acquisitions += 1
                elif fb.attempted:
                    self.backoff_level = min(8, self.backoff_level + 1)
                    self.backoff_clock = fb.slot
            elif k == self.lease_channel:
                release = self.busy_runs[k] >= self.busy_threshold
                if fb.attempted:
                    if fb.ack:
                        self.lease_failures = 0
                    else:
                        self.lease_failures += 1
                        if self.lease_failures >= self.failure_threshold:
                            release = release or bool(self.rng.random() < 0.5)
                if release:
                    self.lease_channel = None
                    self.lease_failures = 0
                    self.busy_runs[k] = 0
                    self.backoff_level = min(8, self.backoff_level + 1)
                    self.backoff_clock = fb.slot
                    self.lease_releases += 1
        self.pending = None

    def begin_evaluation(self, elapsed_slots, seed):
        super().begin_evaluation(elapsed_slots, seed)
        self.backoff_clock -= elapsed_slots
        self.busy_runs[:] = 0
        self.last_busy_clock[:] = -1000000000
        self.lease_failures = 0

    def diagnostics(self):
        return {**super().diagnostics(), 'private_lease_channel': self.lease_channel, 'backoff_level': self.backoff_level, 'lease_acquisitions': self.lease_acquisitions, 'lease_releases': self.lease_releases}

class EnvironmentAdapter:

    def __init__(self, controller: SRJA) -> None:
        self.controller = controller
        self.transmit_intent = False

    def act(self, obs) -> int:
        action, self.transmit_intent = self.controller.act(Observation(int(obs.slot), int(obs.queue_length), int(obs.last_action), obs.last_ack))
        return action

    def update(self, fb) -> None:
        self.controller.update(Feedback(int(fb.slot), int(fb.action), fb.sensed_busy, bool(fb.attempted), fb.ack))

    def diagnostics(self) -> dict:
        return self.controller.diagnostics()
