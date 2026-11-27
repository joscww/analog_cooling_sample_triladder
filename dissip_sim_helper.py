import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
from time import time
from types import SimpleNamespace
from qt_qubit_sys import M_qubit_sys, M_qubit_sys_reduced

_2PI = 2 * np.pi


def ancilla_pm_states(N_fock):
    '''σ_x eigenstates in the qubit ({|0⟩,|1⟩}) subspace of a single site.
    Returns (ket_plus, ket_minus): σ_x eigenstates with eigenvalues (+1, −1),
    i.e. the eigenstates of −Ω(a+a†) with energies (−Ω, +Ω). For N_fock=2 this
    is trivially (|0⟩±|1⟩)/√2; for N_fock≥3 we still restrict to the |0⟩,|1⟩
    two-level subspace (the |2⟩ level is not mixed in by σ_x for the effective
    scheme).'''
    zero = qt.basis(N_fock, 0)
    one  = qt.basis(N_fock, 1)
    ket_plus  = (zero + one).unit()
    ket_minus = (zero - one).unit()
    return ket_plus, ket_minus


def embed_single_site(op_single, site_idx_1based, N_list):
    '''Embed a single-site operator on the qubit at site_idx (1-indexed) into
    the full tensor product space with per-site Fock dims given by N_list.'''
    factors = [qt.qeye(N) for N in N_list]
    factors[site_idx_1based - 1] = op_single
    return qt.tensor(*factors)


def add_drive_reduced(Qsys, qubit_num, Omega, w_GHz):
    '''RWA'd drive at ω=w_GHz on qubit_num. Same shape as Qsys.add_drive but
    projects a/a† through extract_states first when Qsys is reduced (Qsys.a/ad
    stay full-sized after reduction, so add_drive would append dim-mismatched
    terms to a reduced H_time_dep). Adds (Ω/2)(a†·e^{-iωt} + a·e^{iωt}).

    Coefficients: string-form so qutip 5's QobjEvo JIT-compiles them (fastest AND
    picklable across mcsolve workers). If w_GHz==0 the drive is truly static —
    append the operators directly to H_time_dep to skip QobjEvo entirely.'''
    ad = Qsys.ad[qubit_num]
    a  = Qsys.a[qubit_num]
    if hasattr(Qsys, 'indices_n'):
        ad = Qsys.extract_states(ad)
        a  = Qsys.extract_states(a)

    if w_GHz == 0:                     # static drive: (Ω/2)(a + a†)
        Qsys.H_time_dep.append(_2PI * Omega/2 * ad
                                + _2PI * np.conj(Omega/2) * a)
        return

    # Time-dep: string coefficients. `w` is bound at solve time via args=.
    w_ang = _2PI * w_GHz
    Qsys.H_time_dep.append([_2PI * Omega/2 * ad, f'exp(-1j*{w_ang}*t)'])
    Qsys.H_time_dep.append([_2PI * np.conj(Omega/2) * a, f'exp( 1j*{w_ang}*t)'])


class DissipCoolingSim:
    def __init__(self, Qsys, sys_indices, subsys_n=None):
        '''Base class for simulating dissipative cooling of a subsystem of a quantum system.
        Args:
            Qsys:        full-system M_qubit_sys.
            sys_indices: 1-indexed list of qubit labels to treat as the system.
            subsys_n:    None -> subsys uses the full Hilbert space.
                         int or iterable of ints -> restrict the subsys to those particle-
                         number sector(s) via M_qubit_sys_reduced. GS/HES then live within
                         that sector. Useful when the full system doesn't conserve N (e.g.
                         ancillas flip freely) but the subsys still lives in a definite sector.
        '''
        self.Qsys = Qsys
        self.sys_indices = list(sys_indices)
        self.bath_indices = [i for i in range(1, Qsys.M + 1) if i not in self.sys_indices]
        self.subsys_n = subsys_n
        self.subsys = Qsys.subsys(sys_indices, reduce_Hamil_to_n=subsys_n)
        self._reset_cache()
        self.res     = None    # last run's Result-like object (set by run())
        self.metrics = None    # last plot()'s computed metrics dict

    def _reset_cache(self):
        '''Clear the cached bare-subsys eigendecomposition.'''
        self._subsys_gs    = None
        self._subsys_hes   = None
        self._subsys_H     = None
        self._subsys_evals = None
        self._subsys_evecs = None
        self._E0           = None
        self._Etop         = None

    def refresh_subsys(self):
        '''Recompute subsys and drop cached eigendecomposition (call after mutating Qsys).'''
        self.subsys = self.Qsys.subsys(self.sys_indices, reduce_Hamil_to_n=self.subsys_n)
        self._reset_cache()

    def sub_psi(self, psi):
        '''Reduced density matrix of psi on subsys.
        Fast path: when Qsys AND subsys are both reduced, use
        Qsys.ptrace_to_subsys — a cached sparse map that stays in reduced bases
        (no unreduce to the full 3**M tensor space).
        Slow path (unreduced Qsys, or subsys without indices_n): lift to the full
        tensor space, ptrace with qutip, then optionally project to subsys_n.'''
        if hasattr(self.Qsys, 'ptrace_to_subsys') and hasattr(self.subsys, 'indices_n'):
            # Handles kets (cheap Ψ Ψ† path) and density matrices directly.
            return self.Qsys.ptrace_to_subsys(psi, self.subsys, self.sys_indices)
        if hasattr(self.Qsys, 'indices_n'):
            psi = self._unreduce(psi)
        keep0 = [i - 1 for i in self.sys_indices]
        rho = psi.ptrace(keep0)
        if hasattr(self.subsys, 'extract_states'):
            rho = self.subsys.extract_states(rho)
        return rho

    def _unreduce(self, psi):
        '''Lift a reduced-sector Qobj (ket or density matrix) back onto the full
        M_qubit_sys tensor-product Hilbert space, zero-padding outside indices_n.'''
        print("Warning: _unreduce can be slow; if this loops, consider using ptrace_to_subsys")
        idx     = self.Qsys.indices_n
        N_list  = self.Qsys.N
        D_full  = int(np.prod(N_list))
        dims_k  = [list(N_list), [1]*len(N_list)]
        dims_op = [list(N_list), list(N_list)]
        arr     = psi.full()
        if psi.isket:
            full = np.zeros((D_full, 1), dtype=complex)
            full[idx, 0] = arr[:, 0]
            return qt.Qobj(full, dims=dims_k)
        # density matrix
        full = np.zeros((D_full, D_full), dtype=complex)
        full[np.ix_(idx, idx)] = arr
        return qt.Qobj(full, dims=dims_op)

    def _diagonalize_subsys(self):
        '''Diagonalize the bare subsys Hamiltonian and cache full spectrum.'''
        if self._subsys_gs is None:
            evals, evecs = self.subsys.H_static.eigenstates()
            self._subsys_evals = np.array([float(np.real(e)) for e in evals])
            self._subsys_evecs = list(evecs)
            self._subsys_gs  = evecs[0]
            self._subsys_hes = evecs[-1]
            self._subsys_H   = self.subsys.H_static
            self._E0   = float(self._subsys_evals[0])
            self._Etop = float(self._subsys_evals[-1])

    def hes_with_bath(self, bath_ket):
        '''|HES>_sys ⊗ bath_ket on every bath site, in Qsys's (possibly reduced) basis.'''
        return self.with_bath(self._subsys_highest(), bath_ket)

    def with_bath(self, sys_ket, bath_ket):
        '''sys_ket (in subsys's basis, e.g. an eigenvector of subsys.H_static) ⊗ bath_ket on every
        bath site, in Qsys's (possibly reduced) basis.'''
        S = self.subsys
        if hasattr(S, 'indices_n'):                     # lift reduced-subsys ket to its tensor space
            arr = np.zeros((int(np.prod(S.N)), 1), dtype=complex)
            arr[S.indices_n, 0] = sys_ket.full().ravel()
            sys_ket = qt.Qobj(arr, dims=[list(S.N), [1]*len(S.N)])
        psi   = qt.tensor(sys_ket, *[bath_ket]*len(self.bath_indices))
        order = self.sys_indices + self.bath_indices    # site held by each tensor slot
        psi   = psi.permute([order.index(s) for s in range(1, self.Qsys.M + 1)])
        return self.Qsys.extract_states(psi) if hasattr(self.Qsys, 'indices_n') else psi

    def _subsys_ground(self):
        self._diagonalize_subsys()
        return self._subsys_gs

    def _subsys_highest(self):
        self._diagonalize_subsys()
        return self._subsys_hes

    def gs_overlap(self, psi):
        """Ground-state population ⟨gs|ρ_sys|gs⟩ (in [0, 1])."""
        return float(np.real(self.sub_psi(psi).overlap(self._subsys_ground())))

    def hes_overlap(self, psi):
        """Highest-excited-state population ⟨hes|ρ_sys|hes⟩ (in [0, 1])."""
        return float(np.real(self.sub_psi(psi).overlap(self._subsys_highest())))

    def sys_energy(self, psi):
        """⟨H_sys⟩ on the reduced density matrix, in angular units (2π · GHz).
        Conditioned on the subsys_n sector: ρ_sys has trace < 1 when weight has leaked
        to other N_sys, and ⟨H⟩ on the unnormalized ρ is meaningless (H carries an
        N-dependent chemical-potential offset), so we divide by Tr ρ_sys."""
        self._diagonalize_subsys()  # populates _subsys_H
        rho = self.sub_psi(psi)
        tr  = float(np.real(rho.tr()))
        return float(np.real(qt.expect(self._subsys_H, rho))) / tr if tr > 1e-12 else np.nan

    def sys_energy_normalized(self, psi):
        """(E − E_top) / (E_0 − E_top): 1 at the ground state, 0 at the highest state."""
        self._diagonalize_subsys()
        if abs(self._E0 - self._Etop) < 1e-15:
            return 0.0
        return (self.sys_energy(psi) - self._Etop) / (self._E0 - self._Etop)

    def sys_energy_normalized_to_hes(self, psi):
        """(E − E_0) / (E_top − E_0): 0 at the ground state, 1 at the highest state.
        The natural metric when the *target* is the HES rather than the GS."""
        self._diagonalize_subsys()
        if abs(self._E0 - self._Etop) < 1e-15:
            return 0.0
        return (self.sys_energy(psi) - self._E0) / (self._Etop - self._E0)


    # ---- Plot -----------------------------------------------------------------
    def _compute_metrics(self, states):
        '''Compute the 4 target metrics along one trajectory (length nt).'''
        return {
            'gs_pop':   np.array([self.gs_overlap(s)                   for s in states]),
            'hes_pop':  np.array([self.hes_overlap(s)                  for s in states]),
            'E_to_gs':  np.array([self.sys_energy_normalized(s)        for s in states]),
            'E_to_hes': np.array([self.sys_energy_normalized_to_hes(s) for s in states]),
        }

    def plot(self, res=None, tlist=None, ax=None, title=None):
        '''Plot GS/HES-target metrics from a stored or supplied Result.
        If res.trajectories exists (DigitalCool with ntraj > 1), plots trajectory
        means with ±1σ shading. Otherwise plots the single trajectory.'''
        if res is None:
            res = self.res
        if tlist is None:
            tlist = res.times
        trajs = getattr(res, 'trajectories', None)
        if trajs is not None and len(trajs) > 1:
            # Per-trajectory metrics, then mean and std across trajectories.
            per = [self._compute_metrics(t) for t in trajs]
            keys = ('gs_pop', 'hes_pop', 'E_to_gs', 'E_to_hes')
            mean = {k: np.mean([m[k] for m in per], axis=0) for k in keys}
            std  = {k: np.std ([m[k] for m in per], axis=0) for k in keys}
            self.metrics = {**mean, **{f'{k}_std': std[k] for k in keys},
                             'ntraj': len(trajs)}
            traj_label = f'  (ntraj={len(trajs)}, mean ± 1σ)'
        else:
            self.metrics = self._compute_metrics(res.states)
            std = None
            traj_label = ''
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        series = [
            ('gs_pop',   'C0', '-',  r'$\langle \mathrm{GS} | \rho_{\mathrm{sys}} | \mathrm{GS} \rangle$'),
            ('E_to_gs',  'C0', '--', r'$(E - E_{\mathrm{top}}) / (E_0 - E_{\mathrm{top}})$'),
            ('hes_pop',  'C3', '-',  r'$\langle \mathrm{HES} | \rho_{\mathrm{sys}} | \mathrm{HES} \rangle$'),
            ('E_to_hes', 'C3', '--', r'$(E - E_0) / (E_{\mathrm{top}} - E_0)$'),
        ]
        for key, color, ls, label in series:
            y = self.metrics[key]
            ax.plot(tlist, y, color=color, ls=ls, alpha=1.0 if ls == '-' else 0.7,
                    label=label)
            if std is not None:
                ax.fill_between(tlist, y - std[key], y + std[key],
                                color=color, alpha=0.15, lw=0)
        ax.axhline(1.0, color='k', ls=':', lw=0.6, alpha=0.4)
        ax.set_xlabel('Time (ns)')
        ax.set_ylabel(r'target metric ($\to 1$)')
        ax.set_ylim(-0.05, 1.10)
        ax.set_title(title or f'{type(self).__name__}: GS/HES metrics{traj_label}')
        ax.legend(fontsize=8, loc='center right')
        return self.metrics

    def cool_and_plot(self, psi0, tlist, ax=None, title=None,
                       mc=False, ntraj=200, **solver_kwargs):
        '''Run, then plot GS + HES metrics side-by-side so a sign flip or unexpected
        HES occupation is obvious without rerunning. run() sets self.res.'''
        t0 = time()
        res = self.run(psi0, tlist, mc=mc, ntraj=ntraj, **solver_kwargs)
        print(f'{type(self).__name__}.cool_and_plot: {time()-t0:.1f}s')
        metrics = self.plot(res=res, tlist=tlist, ax=ax, title=title)
        return res, metrics


class AnalogCool(DissipCoolingSim):
    '''Analog dissipative cooling'''

    def run(self, psi0, tlist, mc=False, ntraj=200, e_ops=None, **solver_kwargs):
        '''Continuous-time evolution: mesolve (default) or mcsolve. Both store states
        so we can compute metrics post-hoc.'''
        opts = {'store_states': True, **(solver_kwargs.pop('options', {}) or {})}
        if mc:
            # Constant H → default to the 'diag' integrator: one dense eig of H_eff, then
            # exact propagation. Immune to the fast (~Δ) sector phases that make adams
            # crawl, and more accurate (checked vs tight-tolerance adams). mcsolve only:
            # for mesolve it would diagonalize the D²×D² Liouvillian. Caller's options win.
            # diag steps straight between output times, so each jump's root-find brackets a
            # whole tlist interval (norm wiggling at Ω inside it) — qutip's default 25
            # norm_steps can run out; iterations are cheap under diag, so allow many more.
            constant = all(isinstance(h, qt.Qobj) for h in self.Qsys.H_time_dep)
            diag     = {'method': 'diag', 'norm_steps': 500} if constant else {}
            opts = {'map': 'parallel', **diag, **opts}
            print(opts)
            res = self.Qsys.mcsolve(psi0, tlist, ntraj=ntraj, e_ops=e_ops,
                                     options=opts, plot=False, **solver_kwargs)
        else:
            res = self.Qsys.mesolve(psi0, tlist, e_ops=e_ops, options=opts,
                                     plot=False, **solver_kwargs)
        self.res = res
        return res


class DigitalCool(DissipCoolingSim):
    '''Digital cooling: unitary Hamiltonian simulation between reset points, then a
    projective measure-and-reset on each bath qubit. Compared against AnalogCool as
    measure-reset vs. continuous dissipation; incoherent noise on the digital scheme
    is out of scope for now.'''
    def __init__(self, Qsys, sys_indices, meas_op, reset_state, subsys_n=None, seed=None):
        '''
        meas_op:     single-site observable on a bath qubit (its eigenstates define
                     the measurement basis).
        reset_state: single-site ket the bath is reset TO after each measurement.
        seed:        RNG seed for the measurement outcomes.
        '''
        super().__init__(Qsys, sys_indices, subsys_n)
        self.meas_op = meas_op
        self.reset_state = reset_state
        self.rng = np.random.default_rng(seed)
        # "Measure meas_op, then reset to reset_state" as one Kraus set per bath site:
        # K_m = |reset><m| for each eigenvector |m> of meas_op. (Projecting onto the reset
        # state instead would annihilate every outcome orthogonal to it.)
        _, evecs = meas_op.eigenstates()
        self._kraus = {b: [self._embed(reset_state * m.dag(), b) for m in evecs]
                       for b in self.bath_indices}
        self._U  = {}                      # propagator cache: dt (constant H) or (t0 mod period, dt)
        self._Hq = None                    # QobjEvo of a time-dependent H (built on first use)
        self._se = None                    # SESolver for time-dependent H (built on first use)
        self._H_period = None              # set by run(H_period=...) for periodic H(t)
        self._idle, self._idle_mean = None, None   # set by run(idle_mean=...): eigh of static H
        self._warned_trace = False

    def _embed(self, op_single, site):
        '''Single-site op → Qsys's (possibly particle-number-reduced) basis.'''
        op = embed_single_site(op_single, site, self.Qsys.N)
        return self.Qsys.extract_states(op) if hasattr(self.Qsys, 'indices_n') else op

    def _evolve(self, psi, t0, t1):
        '''Unitary evolution from t0 to t1 under the full H (c_ops ignored). H(t) runs on the
        absolute clock of the whole cooling interval — time dependence does NOT restart at 0
        after each reset. Repeated pulses are built into H(t) by the caller, with tlist landing
        on the pulse boundaries. Constant H → cached exact propagator exp(−iH(t1−t0)).
        Periodic H(t) (run(H_period=P)) → one propagator per distinct (t0 mod P, t1 − t0),
        computed once and reused; otherwise each step is integrated with SESolver.'''
        H = self.Qsys.H_time_dep                    # full H list (includes static terms)
        if all(isinstance(h, qt.Qobj) for h in H):
            key = round(float(t1 - t0), 9)
            if key not in self._U:
                self._U[key] = (-1j * (t1 - t0) * sum(H[1:], H[0])).expm()
            return self._U[key] * psi
        if self._Hq is None:                        # build once: QobjEvo setup is the slow part
            self._Hq = qt.QobjEvo(list(H))
        if self._H_period:
            key = (round(float(t0) % self._H_period, 6), round(float(t1 - t0), 6))
            if key not in self._U:
                # nsteps: array coefficients have a kink every t_grid sample, so the adaptive
                # integrator takes ≳ 1 step per sample — qutip's default 2500 runs out by ~1 μs.
                self._U[key] = qt.propagator(self._Hq, [t0, t1], options={
                    'progress_bar': False, 'atol': 1e-10, 'rtol': 1e-8, 'nsteps': 10**7})[-1]
            return self._U[key] * psi
        if self._se is None:
            self._se = qt.SESolver(self._Hq, options={'progress_bar': False, 'nsteps': 10**7})
        return self._se.run(psi, [t0, t1]).states[-1]

    def step(self, psi, t0, t1):
        '''Evolve psi unitarily from t0 to t1, then on each bath site measure meas_op and
        reset to reset_state (one sampled Kraus operator per site).'''
        psi = self._evolve(psi, t0, t1)
        for b in self.bath_indices:
            branches = [K * psi for K in self._kraus[b]]
            p = np.array([float(np.real(br.norm()))**2 for br in branches])
            if not self._warned_trace and abs(p.sum() - 1) > 1e-6:
                # Reduced Qsys: Kraus elements leaving the kept N sectors are dropped.
                print(f'DigitalCool: measure-reset keeps weight {p.sum():.6f} of the state '
                      f'(the rest would leave the Qsys_n sectors); renormalizing.')
                self._warned_trace = True
            k = self.rng.choice(len(p), p=p / p.sum())
            psi = branches[k] / np.sqrt(p[k])
        return psi

    def _idle_evolve(self, psi, tau):
        '''Free evolution for tau under the static part of H (every time-dependent term — pulsed
        χ, Ω(t) — off): exp(−iH_static τ) from the eigendecomposition cached in run().'''
        E, V = self._idle
        v = V @ (np.exp(-1j * E * tau) * (V.conj().T @ psi.full().ravel()))
        return qt.Qobj(v.reshape(-1, 1), dims=psi.dims)

    def _one_trajectory(self, psi0, tlist):
        '''Evolve one stochastic sample path over tlist. Returns (states, physical times), each
        of length nt; the two time axes differ only when random idles are on.'''
        states, elapsed = [psi0], [tlist[0]]
        psi, t_idle     = psi0, 0.0
        for k in range(1, len(tlist)):
            psi = self.step(psi, tlist[k - 1], tlist[k])
            if self._idle is not None:
                tau = self.rng.exponential(self._idle_mean)
                psi, t_idle = self._idle_evolve(psi, tau), t_idle + tau
            states.append(psi)
            elapsed.append(tlist[k] + t_idle)
        return states, elapsed

    def run(self, psi0, tlist, mc=True, ntraj=1, H_period=None, idle_mean=None, **_ignored):
        '''Digital run. tlist is the DISCRETE times at which resets fire; between
        consecutive entries we do closed Hamiltonian evolution + measure-and-reset.
        H(t) is evaluated at absolute time (tlist[0] → tlist[-1]), not restarted per step.
        H_period: if H(t + P) = H(t) (e.g. a repeating pulse pattern of P ns), each distinct
        step's propagator is computed once and reused — the caller guarantees periodicity.
        idle_mean: randomization (Lloyd–Abanin step R). After each measure-reset, idle for
        τ ~ Exp(idle_mean) ns under the static part of H only; the H(t) clock pauses meanwhile,
        so tlist / H_period are unaffected. Physical times per trajectory → res.elapsed.
        mc must be True (measurement is intrinsically stochastic); c_ops on Qsys are
        ignored — we want to compare unitary+measurement to continuous dissipation.
        ntraj > 1 runs that many independent trajectories for ensemble-averaged metrics.
        Returns SimpleNamespace(states, times, trajectories); res.states aliases
        trajectories[0] for compatibility with single-shot consumers.'''
        if not mc:
            raise ValueError('DigitalCool.run requires mc=True: projective measurement '
                              'is stochastic. To compare against AnalogCool without '
                              'measurement noise, use AnalogCool.run(mc=False).')
        if not psi0.isket:
            raise ValueError('DigitalCool.run requires a pure |psi0> ket; '
                              'measure_observable does not accept density matrices.')
        if self.Qsys.c_ops:
            print(f'DigitalCool.run: Qsys has {len(self.Qsys.c_ops)} c_ops; '
                  f'ignoring them for this run (unitary + measure-reset only).')
        tlist = np.asarray(tlist)
        self._U, self._Hq, self._se = {}, None, None   # pick up any change to Qsys's H since last run
        self._H_period = H_period
        self._idle, self._idle_mean = None, idle_mean
        if idle_mean:
            Hs = [h for h in self.Qsys.H_time_dep if isinstance(h, qt.Qobj)]
            self._idle = np.linalg.eigh(sum(Hs[1:], Hs[0]).full())
        t0 = time()
        runs = [self._one_trajectory(psi0, tlist) for _ in range(ntraj)]
        trajectories = [r[0] for r in runs]
        elapsed      = np.array([r[1] for r in runs])
        if H_period:
            print(f'DigitalCool.run: {len(self._U)} distinct propagators for {len(tlist) - 1} steps '
                  f'× {ntraj} traj, {time() - t0:.1f}s')
        if idle_mean:
            print(f'DigitalCool.run: random idles (mean {idle_mean:.0f} ns) → physical end time '
                  f'{elapsed[:, -1].mean()/1e3:.1f} ± {elapsed[:, -1].std()/1e3:.1f} μs '
                  f'(pulse clock {tlist[-1]/1e3:.1f} μs)')
        self.res = SimpleNamespace(states=trajectories[0], times=tlist,
                                    trajectories=trajectories, elapsed=elapsed)
        return self.res


# ---- Builder (moved from 26-10-1_pulsed_cooling.ipynb, cell 2) ----
def triladder_cooling_effective(
    M_total, n_bath, J_NN, J_NNN, Omega, kappa, chi,
    coupling_type='NN', digital=False, chi_rung=None,
    U_val=0.180, N_fock=2, RWA=True, verbose=False,
    Qsys_n=None, subsys_n=None, t_grid=None, chi_info=None,
    T2=None, ancillas_have_T2s=False, T1=None, sys_detuning=None,
):
    '''Build an M-qubit triangular-ladder cooler at the *effective-Hamiltonian* level.

    digital=False (default): returns AnalogCool with a |−><+| Lindblad on each
      ancilla (rate κ) — continuous dissipation.
    digital=True: returns DigitalCool with meas_op = σ_x and reset_state = |−⟩;
      κ is ignored. Drive cooling via cooler.run(psi0, tlist_reset, mc=True, ntraj=…).

    Geometry:
      `n_bath` ancillas total, placed alternately: left, right, left, right, ...
      n_bath=1 → [1]; n_bath=2 → [1, M]; n_bath=3 → [1, M, 2]; n_bath=4 → [1, M, 2, M-1].
      Passing n_bath=2 matches the old n_bath_per_edge=1 geometry.

    Time dependence (Omega, chi, chi_rung): each may be
      - a number                      → static term (keeps H constant: diag mcsolve, steady state)
      - an array sampled on `t_grid`  → interpolated qutip coefficient (picklable, any pulse shape)
      - a callable f(t)               → python coefficient (may not pickle to parallel mcsolve)
    H(t) is evaluated on the absolute clock of the whole run (analog and digital).

    Parameters:
      M_total, n_bath, J_NN, J_NNN: geometry and system hoppings (cyclic GHz)
      Omega:                        ancilla σ_x drive (splitting) — one value for all ancillas,
                                    or a list/tuple with one entry PER ANCILLA, in ancilla order
                                    (n_bath=2: [Ω_q1, Ω_M]). Entries follow the rules above.
      kappa:                        effective |−><+| decay rate
      chi, coupling_type:           ancilla↔system coupling (NN, ZN, NZ, ZZ, ZX or NX), cyclic GHz.
                                    ZX / NX change N_sys, so they need Qsys_n=None (full Hilbert space).
                                    Applied to ancilla-leg (d=±2) neighbors.
      chi_rung:                     optional ancilla-rung (d=±1) coupling. Defaults
                                    to `chi` (uniform coupling, back-compat). Set to
                                    a smaller value to mirror the physical geometry
                                    where the tunable coupler is on the leg only.
      t_grid:                       sample times (ns) for any array-valued Omega / chi.
      chi_info:                     optional text describing χ(t) (e.g. ChiSchedule.label), kept in
                                    cooler.params for plot titles only.
      T2, ancillas_have_T2s:        T2 (ns, one float) for every system qubit — and the ancillas too if
                                    ancillas_have_T2s — via M_qubit_sys's T2s: pure dephasing c_op
                                    √(2/T2)·n per qubit (no T1). It lives in Qsys.c_ops, so it acts in
                                    AnalogCool runs (and steady_state_block); DigitalCool ignores c_ops.
      sys_detuning:                 optional static on-site potential Σ ε_j n_j on the system qubits, one
                                    ε_j (cyclic GHz) per system site in order (n_bath=2: q2..q7) —
                                    symmetry breaking / disorder. Not part of the target: the HES used by
                                    hes_overlap is still that of the bare system Hamiltonian.
      digital:                      False → AnalogCool, True → DigitalCool
      U_val, N_fock, RWA:           transmon anharmonicity, Fock cutoff, RWA on hoppings

    Returns:
      cooler (AnalogCool or DigitalCool), with the build parameters in cooler.params
      (Omega, kappa, chi, chi_rung, coupling_type, chi_info, T2, ancillas_have_T2s, sys_detuning) — run_cooler's
      titles read them there.
    '''
    coupling_type = coupling_type.upper()
    if coupling_type not in ('NN', 'ZN', 'NZ', 'ZZ', 'ZX', 'NX'):
        raise ValueError(f"coupling_type must be 'NN', 'ZN', 'NZ', 'ZZ', 'ZX' or 'NX', got {coupling_type!r}")
    if coupling_type in ('ZX', 'NX') and Qsys_n is not None:
        raise ValueError(f'{coupling_type} changes N_sys: use Qsys_n=None (full Hilbert space)')
    if chi_rung is None:
        chi_rung = chi

    is_static = lambda x: np.ndim(x) == 0 and not callable(x)

    def coeff(f, scale):
        '''Time dependence f → qutip coefficient for scale·f(t): callable, or array on t_grid.'''
        if callable(f):
            return lambda t: scale * f(t)
        f = np.asarray(f, dtype=float)
        if t_grid is None or f.shape != np.shape(t_grid):
            raise ValueError(f'array-valued Omega/chi needs t_grid of the same shape (got {f.shape} '
                             f'vs {None if t_grid is None else np.shape(t_grid)}); for one value '
                             f'per ancilla pass Omega as a list, not an array')
        # order=1 (linear): local, so a periodic sample pattern gives an exactly periodic H(t).
        # qutip's default cubic spline overshoots ~4% right after every step in Ω.
        return qt.coefficient(scale * f, tlist=np.asarray(t_grid, dtype=float), order=1)

    # ---- Alternate L, R, L, R, ... from the edges inward. ----
    left_next, right_next = 1, M_total
    ancilla_idx = []
    for k in range(n_bath):
        if k % 2 == 0:
            ancilla_idx.append(left_next);  left_next  += 1
        else:
            ancilla_idx.append(right_next); right_next -= 1
    if left_next > right_next + 1:
        raise ValueError(f'n_bath={n_bath} leaves no room for the system on M_total={M_total}')
    sys_indices = [i for i in range(1, M_total + 1) if i not in ancilla_idx]

    # ---- Dephasing: T2 on the system qubits, and on the ancillas if asked ----
    T2s = (None if T2 is None else
           [T2 if (i in sys_indices or ancillas_have_T2s) else None for i in range(1, M_total + 1)])

    # ---- System-only NN + NNN hopping ----
    couplings = {}
    for a, b in zip(sys_indices[:-1], sys_indices[1:]):
        couplings[(a, b)] = J_NN
    for a, b in zip(sys_indices[:-2], sys_indices[2:]):
        if J_NNN != 0:
            couplings[(a, b)] = J_NNN

    if Qsys_n is None:
        Qsys = M_qubit_sys(
            w=[0.0]*M_total, U=[U_val]*M_total,
            couplings=couplings, T1s=T1, T2s=T2s, RWA=RWA, N=N_fock, verbose=verbose,
        )
    else:
        Qsys = M_qubit_sys_reduced(
            w=[0.0]*M_total, U=[U_val]*M_total,
            couplings=couplings, T1s=T1, T2s=T2s, RWA=RWA, N=N_fock,
            reduce_Hamil_to_n=Qsys_n, verbose=verbose,
        )

    # ---- σ_x drive on each ancilla, resonant at ω=0 (ancilla is at 0 here). ----
    # −Ω so |−⟩ is high-energy, matching the |−><+| decay convention. One Ω per ancilla.
    Omegas = list(Omega) if isinstance(Omega, (list, tuple)) else [Omega] * n_bath
    if len(Omegas) != n_bath:
        raise ValueError(f'Omega list has {len(Omegas)} entries for {n_bath} ancillas {ancilla_idx}')
    for anc, Om in zip(ancilla_idx, Omegas):
        if is_static(Om):
            add_drive_reduced(Qsys, anc, Omega=-Om, w_GHz=0.0)
        else:                                    # (Ω(t)/2)(a + a†), same −sign convention
            Qsys.add_term_to_H(_2PI / 2 * (Qsys.a[anc] + Qsys.ad[anc]), time_dep=coeff(Om, -1.0))

    # ---- Ancilla-system coupling: each ancilla to its NN + NNN sys neighbors. ----
    # First letter = ancilla side, second = system side (N = n, Z = n − ½):
    # NN:  n_anc · n_nbr                 (native dispersive coupling, via Qsys.nn)
    # ZN:  (n_anc − ½) · n_nbr           drops NN's static χ/2·n_nbr potential on the system
    # NZ:  n_anc · (n_nbr − ½)           drops NN's static χ/2·n_anc detuning of the ancilla
    # ZZ:  (n_anc − ½) · (n_nbr − ½)     drops both
    #      All four share the flip term (χ/4) Z_anc Z_nbr that moves energy; they differ only
    #      by single-site detunings (NN = ZZ + ½n_anc + ½n_nbr − ¼).
    # ZX:  (n_anc − ½) · (a + a†)_nbr  (Z on ancilla, X on system qubit) — changes N_sys by ±1
    # NX:  n_anc · (a + a†)_nbr = ZX + ½ (a + a†)_nbr, i.e. ZX plus a static σx drive χ/2 on the neighbour
    # Rung (d=±1) uses chi_rung; leg (d=±2) uses chi.
    for anc in ancilla_idx:
        for d in (-2, -1, 1, 2):
            nbr = anc + d
            if nbr not in sys_indices:
                continue
            chi_here = chi_rung if abs(d) == 1 else chi
            if coupling_type in ('NN', 'ZN', 'NZ', 'ZZ'):
                base = Qsys.nn(anc, nbr)
                if coupling_type in ('ZN', 'ZZ'):
                    base = base - 0.5 * Qsys.n_ops[nbr]
                if coupling_type in ('NZ', 'ZZ'):
                    base = base - 0.5 * Qsys.n_ops[anc]          # ZZ's constant +¼ dropped
            else:                                # 'ZX' / 'NX' (unreduced Qsys only, checked above)
                base = Qsys.n_ops[anc] * (Qsys.a[nbr] + Qsys.ad[nbr])
                if coupling_type == 'ZX':
                    base = base - 0.5 * (Qsys.a[nbr] + Qsys.ad[nbr])
            if is_static(chi_here):
                Qsys.add_term_to_H(_2PI * chi_here * base, already_reduced=True)
            else:
                Qsys.add_term_to_H(_2PI * base, time_dep=coeff(chi_here, 1.0), already_reduced=True)

    # ---- Static on-site potential on the system qubits ----
    if sys_detuning is not None:
        if len(sys_detuning) != len(sys_indices):
            raise ValueError(f'sys_detuning needs one value per system site {sys_indices}, got {len(sys_detuning)}')
        for site, eps in zip(sys_indices, sys_detuning):
            if eps:
                Qsys.add_term_to_H(_2PI * eps * Qsys.n_ops[site], already_reduced=True)

    # ---- Ancilla reset: analog = |−><+| Lindblad, digital = σ_x measure + reset to |−⟩. ----
    ket_plus, ket_minus = ancilla_pm_states(N_fock)
    if digital:
        meas_op = ket_plus * ket_plus.dag() - ket_minus * ket_minus.dag()   # σ_x
        cooler  = DigitalCool(Qsys, sys_indices, meas_op=meas_op,
                              reset_state=ket_minus, subsys_n=subsys_n)
    else:
        for anc in ancilla_idx:
            L_single = ket_minus * ket_plus.dag()
            L = embed_single_site(L_single, anc, Qsys.N)
            Qsys.add_c_op(np.sqrt(_2PI * kappa) * L)
        cooler = AnalogCool(Qsys, sys_indices, subsys_n=subsys_n)
    cooler.params = dict(Omega=Omega, kappa=None if digital else kappa, chi=chi, chi_rung=chi_rung,
                         coupling_type=coupling_type, chi_info=chi_info,
                         T2=T2, ancillas_have_T2s=ancillas_have_T2s, sys_detuning=sys_detuning)
    return cooler