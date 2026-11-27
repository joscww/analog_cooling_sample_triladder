import matplotlib.pyplot as plt
import qutip as qt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from tqdm.notebook import tqdm
from scipy.optimize import curve_fit
from time import time 
from functools import lru_cache
from fractions import Fraction
import itertools
import bezier

_2pi = 2*np.pi
_2PI = 2*np.pi
TAU = 2*np.pi

def ncorr_label(pair1, pair2):
    return rf"$\langle \hat{{n}}_{{{''.join(str(i) for i in pair1)}}} ~\hat{{n}}_{{{''.join(str(i) for i in pair2)}}} \rangle$"

def jcorr_label(pair1, pair2):
    return rf"$\langle \hat{{J}}_{{{''.join(str(i) for i in pair1)}}} ~\hat{{J}}_{{{''.join(str(i) for i in pair2)}}} \rangle$"


class M_qubit_sys():
    def __init__(self, w, U, couplings={}, time_deps={}, T1s=None, T2s=None, RWA=True, N=3, verbose=True):
        '''Initializes an M-qubit system.
        args: w: list of M bare frequencies (GHz)
              U: list of M anharmonicities (GHz). time-dependence of U currently not supported.
              couplings: dict, {(i,j} : kij}, where i and j are qubit int labels (1-indexed) and kij is the coupling strength (GHz)
              time_deps: dict, {i or (i,j) : lambda t}, where the lambda gives a time-dependence (ns to GHz) for the particular qubit w or coupling kij
              T1s: list of M T1s (ns), or None. [1, None] -> qubit 2 has no decay.
              T2s: list of M T2s (ns), or None. [1, None] -> qubit 2 has no decay.
              RWA: Whether or not to take the rotating wave approximation
              N: int, number of Fock states. 3 is usually sufficient.
              verbose: print computation time when diagonalizing Hamiltonian
              reduce_Hamil_to_n: None or int. if int, reduce the Hamiltonian to the n-particle subspace.
        Attributes:
            n_ops:    list of M number operators, pass into e_ops
            num_ops: 0-indexed list of M number operators, also reduced if applicable
            H_static: non-time-dependent Hamiltonian, units of 2π/ns
            H_time_dep : time-dependent Hamiltonian, time units are ns
        '''
        self.verbose = verbose

        M = len(w)
        assert len(w) == len(U)
        
        w = np.asarray(w, dtype=float)
        U = np.asarray(U, dtype=float)
        w = np.insert(w, 0, None) # So we can 1-index
        U = np.insert(U, 0, None) # So we can 1-index
        self.w = w
        self.U = U

        self.couplings = couplings
        self.time_deps = time_deps

        if hasattr(N, '__iter__'):
            self.N = list(N)
        else:
            self.N = [N]*M
        self.M = M
        self.RWA = RWA

        
        

        a = {}
        ad = {}
        n_ops = {}
        
        H_static = 0
        H_time_dep = []

        # Everything will be 1-indexed from now on (except IxM)
        IxM = [qt.qeye(_N) for _N in self.N]

        # Create single-qubit Hamiltonians
        for i in range(1, M+1):
            _N = self.N[i-1]
            create = qt.create(_N)
            destroy = qt.destroy(_N)
            num = qt.num(_N)
             # annihilation operator
            _a = IxM.copy()
            _a[i-1] = destroy
            a[i] = qt.tensor(*_a)
             # creation operator
            _ad = IxM.copy()
            _ad[i-1] = create
            ad[i] = qt.tensor(*_ad)
            # number operator
            _n_op = IxM.copy()
            _n_op[i-1] = num
            n_ops[i] = qt.tensor(*_n_op)
    
            # qubit Hamiltonian: ω * ad*a - U/2 * ad*a(ad*a - 1)
            H_static += _2PI*w[i] * ad[i]*a[i] - _2PI*U[i]/2 * (ad[i]*a[i])*(ad[i]*a[i] - 1)
            
            if i in time_deps:
                H_time_dep.append([_2PI*ad[i]*a[i], time_deps[i]])
                H_time_dep.append(-_2PI*U[i]/2 * (ad[i]*a[i])*(ad[i]*a[i] - 1))
            else:
                H_time_dep.append(_2PI*w[i] * ad[i]*a[i] - _2PI*U[i]/2 * (ad[i]*a[i])*(ad[i]*a[i] - 1))

        # Create coupling Hamiltonians
        for (i, j), kij in couplings.items():
            if RWA:
                hop = _2PI * (kij * a[i]*ad[j] + np.conj(kij) * a[j]*ad[i])
            else:
                if np.iscomplexobj(np.asarray(kij)) and np.imag(kij) != 0:
                    raise ValueError('complex couplings require RWA=True')
                hop = _2PI * kij * (a[i] + ad[i]) * (a[j] + ad[j])

            H_static += hop
            if (i, j) in time_deps:
                if not RWA:
                    print("Warning: complex time-dependent couplings currently not supported without RWA.")
                H_time_dep.append([_2PI * a[i]*ad[j], time_deps[(i,j)]])
                H_time_dep.append([_2PI * a[j]*ad[i], lambda t, c=time_deps[(i,j)]: np.conj(c(t))])
            else:
                H_time_dep.append(hop)

        # Create collapse operators
        self.T1s = T1s
        self.T2s = T2s
        T1s = [None]*M if T1s is None else T1s
        T1s = [T1s.get(j, None) for j in range(1, M+1)] if isinstance(T1s, dict) else T1s
        T1s = np.insert(T1s, 0, None) # So we can 1-index
        # T1 Relaxation
        c_ops = [np.sqrt(1/T1s[j])*a[j] for j in range(1,M+1) if T1s[j] is not None]
        # Implement dephasing
        T2s = [None]*M if T2s is None else T2s
        T2s = [T2s.get(j, None) for j in range(1, M+1)] if isinstance(T2s, dict) else T2s
        T2s = np.insert(T2s, 0, None) # So we can 1-index
        for j in range(1, M+1):
            if T2s[j] is not None:
                gamma = 1/T2s[j] - (1/(2*T1s[j]) if T1s[j] is not None else 0) # = 1/Tphi
                c_ops.append(np.sqrt(gamma/2)*2*n_ops[j]) #sqrt(gamma/2)*sigmaz, but sigmaz = 2*n - I, and I doesn't do anything in Lindblad
            
        self.c_ops = c_ops               

        # 1-indexed (technically dicts)
        self.a = a
        self.ad = ad
        self.n_ops = n_ops

        self.H_static = H_static
        self.H_time_dep = H_time_dep

        # 0 indexed n_ops, for use in a single list
        self.num_ops = [self.n_ops[k] for k in sorted(self.n_ops)]

        self._diagonalized = False

    def plot_connectivity(self):
        """
        Visualizes the system topology. 
        Nodes: Labeled with (Index, Frequency). Color shows frequency scale.
        Edges: Labeled with Coupling Strength (GHz).
        """
        import networkx as nx
        import matplotlib.pyplot as plt

        G = nx.Graph()
        G.add_nodes_from(range(1, self.M + 1))
        
        # 1. Create Node Labels (Index + Frequency)
        # self.w is 1-indexed based on your __init__
        node_labels = {i: f"Q{i}\n{self.w[i]:.2f} GHz" for i in range(1, self.M + 1)}
        
        # 2. Create Edge Labels (Couplings)
        edge_labels = {}
        for (i, j), kij in self.couplings.items():
            G.add_edge(i, j)
            edge_labels[(i, j)] = f"{kij*1000:.1f} MHz" # MHz often easier to read for kij

        # 3. Frequency-based coloring
        freqs = [self.w[i] for i in range(1, self.M + 1)]
        
        # 4. Layout and Drawing
        pos = nx.spring_layout(G)
        plt.figure(figsize=(10, 7))
        
        nodes = nx.draw_networkx_nodes(G, pos, 
                                    node_color=freqs, 
                                    cmap=plt.cm.viridis, 
                                    node_size=1500, 
                                    alpha=0.8)
        
        nx.draw_networkx_edges(G, pos, width=2, edge_color='gray', alpha=0.5)
        nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=10, font_weight='bold')
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='darkred')

        # Add a colorbar to explain the node colors
        plt.colorbar(nodes, label='Frequency (GHz)')
        plt.title("System Connectivity & Energy Landscape")
        plt.axis('off')
        plt.show()

    def reducible_Qobj(func):
        def wrapper(self, *args, **kwargs):
            result = func(self, *args, **kwargs)
            # If we are in a reduced system and if result is a Qobj
            if hasattr(self, 'indices_n') and isinstance(result, qt.Qobj):
                return self.extract_states(result)
            
            return result
        return wrapper

    @reducible_Qobj
    def fock(self,n):
        '''Convience function for qt.fock'''
        return qt.fock(self.N, n)
    @reducible_Qobj
    def basis(self,n):
        return self.fock(n)

    # a and ad -> 0 in fixed qubit subspace, so can't use directly on Jhat
    @reducible_Qobj
    def sigmax(self, qubit_num):
        '''Returns the sigmax operator for a particular qubit (1-indexed)'''
        return self.a[qubit_num] + self.ad[qubit_num]
    @reducible_Qobj
    def sigmay(self, qubit_num):
        '''Returns the sigmay operator for a particular qubit (1-indexed)'''
        return -1j*self.a[qubit_num] + 1j*self.ad[qubit_num]
    @reducible_Qobj
    def sigmaz(self, qubit_num):
        '''Returns the sigmaz operator for a particular qubit (1-indexed)'''
        return 2*self.n_ops[qubit_num]# - qt.qeye(self.H_static.shape[0])

    def nn(self, qubit1, qubit2):
        '''Returns the product of number operators for two qubits (1-indexed)'''
        return self.n_ops[qubit1] * self.n_ops[qubit2]
    
    def ZZ(self, qubit1, qubit2):
        '''Returns the product of number operators for two qubits (1-indexed)'''
        return self.sigmaz(qubit1) * self.sigmaz(qubit2)

    
    def subsys(self, qubit_indices, reduce_Hamil_to_n=None):
        '''Return a new M_qubit_sys(_reduced) with only qubit_indices (1-indexed) kept.
        Couplings and time_deps referencing dropped qubits are silently discarded.'''
        assert all(1 <= q <= self.M for q in qubit_indices)
        qset  = set(qubit_indices)
        w_sub = np.asarray(self.w)[qubit_indices] # 1-indexed, so this works
        U_sub = np.asarray(self.U)[qubit_indices] # 1-indexed, so this works
        N_sub = [self.N[q-1] for q in qubit_indices]
        # Relabel from original qubit indices to the new 1..len(qubit_indices) ordering.
        relabel = {orig: new for new, orig in enumerate(qubit_indices, start=1)}
        couplings_sub = {(relabel[i], relabel[j]): kij for (i,j), kij in self.couplings.items()
                         if i in qset and j in qset}
        time_deps_sub = {}
        for k, v in self.time_deps.items():
            if isinstance(k, int):
                if k in qset: time_deps_sub[relabel[k]] = v
            else:
                if all(q in qset for q in k): time_deps_sub[tuple(relabel[q] for q in k)] = v
        T1s_full = self.T1s if self.T1s is not None else [None]*self.M
        T2s_full = self.T2s if self.T2s is not None else [None]*self.M
        T1s_sub = [T1s_full[q-1] for q in qubit_indices]
        T2s_sub = [T2s_full[q-1] for q in qubit_indices]

        if reduce_Hamil_to_n is None:
            return M_qubit_sys(w_sub, U_sub, couplings=couplings_sub, time_deps=time_deps_sub,
                               T1s=T1s_sub, T2s=T2s_sub, RWA=self.RWA, N=N_sub, verbose=self.verbose)
        else:
            return M_qubit_sys_reduced(w_sub, U_sub, couplings=couplings_sub, time_deps=time_deps_sub,
                                       T1s=T1s_sub, T2s=T2s_sub, RWA=self.RWA, N=N_sub,
                                       reduce_Hamil_to_n=reduce_Hamil_to_n, verbose=self.verbose)
        
    def embed_system(self, psi, qubit_indices, force_truncate=False):
        '''Embed a smaller-system ket OR density matrix into this system's Hilbert
        space, with |0> on unspecified sites. Subsystems of psi map one-to-one to
        qubit_indices. Truncates psi Fock dims down to self.N if force_truncate=True
        (else raises). Raises if the result would fall outside a reduced sector.'''
        assert psi.isket or psi.isoper
        assert len(qubit_indices) == len(psi.dims[0])
        assert len(set(qubit_indices)) == len(qubit_indices)
        assert all(1 <= q <= self.M for q in qubit_indices)

        # Truncate psi per-site if too big. For kets: 1D-per-subsystem tensor;
        # for density matrices: same on the row axes, mirror on the col axes.
        sys_N_at   = [self.N[q - 1] for q in qubit_indices]
        psi_dims_0 = list(psi.dims[0])
        if any(pN > sN for pN, sN in zip(psi_dims_0, sys_N_at)):
            if not force_truncate:
                raise ValueError(f'psi Fock dims {psi_dims_0} exceed system {sys_N_at}; '
                                 f'pass force_truncate=True.')
            if psi.isket:
                for ax, (q, pN, sN) in enumerate(zip(qubit_indices, psi_dims_0, sys_N_at)):
                    if pN > sN:
                        per_lvl = np.abs(psi.ptrace(ax).diag())
                        print(f'  embed_system: truncating qubit {q} N={pN}->{sN}, '
                              f'discarded pop = {per_lvl[sN:].sum():.4e}')
                arr  = psi.full().reshape(psi_dims_0)
                arr  = arr[tuple(slice(0, sN) for sN in sys_N_at)]
                flat = arr.reshape(-1, 1)
                psi  = qt.Qobj(flat / np.linalg.norm(flat),
                               dims=[sys_N_at, [1]*len(sys_N_at)])
            else:
                for ax, (q, pN, sN) in enumerate(zip(qubit_indices, psi_dims_0, sys_N_at)):
                    if pN > sN:
                        per_lvl = np.abs(psi.ptrace(ax).diag())
                        print(f'  embed_system: truncating qubit {q} N={pN}->{sN}, '
                              f'discarded pop = {per_lvl[sN:].sum():.4e}')
                arr = psi.full().reshape(psi_dims_0 + psi_dims_0)
                slc = tuple(slice(0, sN) for sN in sys_N_at) * 2
                arr = arr[slc]
                D   = int(np.prod(sys_N_at))
                mat = arr.reshape(D, D)
                mat = mat / np.trace(mat)
                psi = qt.Qobj(mat, dims=[sys_N_at, sys_N_at])

        # Build the full-space object: tensor with |0><0|'s (or |0>'s) on untouched sites, permute.
        untouched = [q for q in range(1, self.M + 1) if q not in qubit_indices]
        if psi.isket:
            fillers = [qt.basis(self.N[q-1], 0) for q in untouched]
        else:
            fillers = [qt.basis(self.N[q-1], 0).proj() for q in untouched]
        combined = qt.tensor(psi, *fillers) if untouched else psi
        current  = list(qubit_indices) + untouched
        full     = combined.permute([current.index(q) for q in range(1, self.M + 1)])

        # If reduced to a particle sector, disallow embedding that lands outside it.
        # Use sparse access -- densifying `full` would blow up for large M/N.
        if getattr(self, 'Hamil_n', None) is not None:
            csr = full.to("CSR").data_as("csr_matrix")
            if full.isket:
                rows, _ = csr.nonzero()
                vals    = np.abs(csr.data)
                mask    = vals > 1e-12
                pop_idx = np.unique(rows[mask])
                lost    = lambda miss: float(np.sum(vals[np.isin(rows, miss)]**2))
            else:
                diag    = np.abs(csr.diagonal())
                pop_idx = np.nonzero(diag > 1e-12)[0]
                lost    = lambda miss: float(diag[miss].sum())
            missing = np.setdiff1d(pop_idx, self.indices_n)
            if len(missing):
                raise ValueError(f'embedded state has {lost(missing):.4e} population '
                                 f'outside reduced sector Hamil_n={self.Hamil_n}.')
        return full

    def add_drive(self, qubit_num, Ω, ω_GHz, envelope=None, add_to_static_H=False):
        if envelope is None: envelope = lambda t: 1

        self.H_time_dep.append([_2PI*        Ω/2 *self.ad[qubit_num], lambda t: np.exp(-1j*_2PI*ω_GHz*t) * envelope(t)])
        self.H_time_dep.append([_2PI*np.conj(Ω/2)* self.a[qubit_num], lambda t: np.exp(+1j*_2PI*ω_GHz*t) * envelope(t)])
        # self.H_time_dep.append([_2PI*        Ω/2 *(self.a[qubit_num]+self.ad[qubit_num]), lambda t: np.cos(_2PI*ω_GHz*t) * envelope(t)])
        if add_to_static_H:
            self.H_static += _2PI*Ω/2 * (self.a[qubit_num]+self.ad[qubit_num])

    def add_term_to_H(self, op, time_dep=None, already_reduced=False):
        '''Append an arbitrary operator to the Hamiltonian.
        Args:
            op: a Qobj on the FULL (unreduced) Hilbert space, unless already_reduced=True.
                Should already include the 2π factor if the caller wants "cyclic-GHz" units;
                by convention here we take `op` in ANGULAR units (units of 2π/ns), matching
                self.H_static.
            time_dep: None -> static term; callable t -> coefficient makes it a QuTiP time-dep pair.
            already_reduced: if self is _reduced and the caller has already projected `op`
                onto the reduced subspace, skip the projection.
        '''
        if hasattr(self, 'indices_n') and not already_reduced:
            op = self.extract_states(op)
        if time_dep is None:
            self.H_static = self.H_static + op
            self.H_time_dep.append(op)
        else:
            self.H_time_dep.append([op, time_dep])
        self._diagonalized = False

    def add_hopping(self, i, j, kij, time_dep=None, RWA=None):
        '''Append a hopping term. Mirrors __init__ handling: for time-dep, the
        callable IS the coupling coefficient (kij is used only for bookkeeping /
        subsys reconstruction).
        `kij` is in cyclic GHz.'''
        if RWA is None:
            RWA = self.RWA
        self.couplings[(i, j)] = kij
        if time_dep is not None:
            if not RWA:
                print("Warning: complex time-dependent couplings currently not supported without RWA.")
            self.time_deps[(i, j)] = time_dep
            self.add_term_to_H(_2PI * self.a[i]*self.ad[j], time_dep=time_dep)
            self.add_term_to_H(_2PI * self.a[j]*self.ad[i],
                               time_dep=lambda t, c=time_dep: np.conj(c(t)))
        else:
            if RWA:
                op = _2PI * (kij * self.a[i]*self.ad[j] + np.conj(kij) * self.a[j]*self.ad[i])
            else:
                if np.iscomplexobj(np.asarray(kij)) and np.imag(kij) != 0:
                    raise ValueError('complex couplings require RWA=True')
                op = _2PI * kij * (self.a[i] + self.ad[i]) * (self.a[j] + self.ad[j])
            self.add_term_to_H(op)

    def add_c_op(self, c_op, already_reduced=False):
        '''Append a Lindblad collapse operator. `c_op` should already carry any √rate prefactor.'''
        if hasattr(self, 'indices_n') and not already_reduced:
            c_op = self.extract_states(c_op)
        self.c_ops.append(c_op)

    def plot_energies(self, tlist, w12 = False):
        '''plot all qubit energies'''
        for j in range(1, self.M+1):
            if w12:
                U = self.U[j]
            else:
                U = 0

            if j in self.time_deps:
                plt.plot(tlist+0.005*tlist[-1]*j, self.time_deps[j](tlist) - U, label=f"Qubit {j}")
            else:
                plt.plot(tlist+0.005*tlist[-1]*j, np.full(tlist.shape, self.w[j]), label=f"Qubit {j}")
        if not w12:
            plt.legend()
        plt.ylabel("Detuning (GHz)")
        plt.xlabel("Time (ns)")
        plt.title("Qubit Frequencies versus Time")
        # plt.show()

    def time_dep_systems(self, tlist):
        '''Generate a list of M_qubit_sys objects with the time-dependent parameters at each time in tlist.
        Args:
            tlist: list of times (ns)
        Returns:
            list of M_qubit_sys objects'''
        if not isinstance(tlist, (list, tuple, np.ndarray)):
            tlist = [tlist]

        for i, t in enumerate(tqdm(tlist)):
            w = np.copy(self.w)
            U = np.copy(self.U)
            couplings = self.couplings.copy()

            for key, time_dep_func in self.time_deps.items():
                if isinstance(key, int):
                    w[key] = time_dep_func(t)
                elif isinstance(key, tuple):
                    couplings[key] = time_dep_func(t)

            if "Hamil_n" in dir(self):
                new_M_qubit_sys = M_qubit_sys_reduced(w[1:], U[1:], couplings, RWA=self.RWA, N=self.N, reduce_Hamil_to_n=self.Hamil_n, verbose=False)
            else:
                new_M_qubit_sys = M_qubit_sys(w[1:], U[1:], couplings, RWA=self.RWA, N=self.N, verbose=False)

            yield new_M_qubit_sys
    
    def system_t0(self):
        '''Return the M_qubit_sys object with the time-dependent parameters at t=0.'''
        return next(self.time_dep_systems(0))

    def time_dep_eigenergies(self, tlist,num_states=0,color=None, plot=True):
        '''Plot the eigenenergies of the time-dependent Hamiltonian versus time.
        Args:
            num_states: maximum number of states to plot.'''

        energies = []
        for i, Qsys in enumerate(self.time_dep_systems(tlist)):
            energies.append(Qsys.energies()[-num_states:])

        energies = np.array(energies)
        if plot:
            for i in range(energies.shape[1]):
                plt.plot(tlist+0.000*tlist[-1]*i, 1000*energies[:,i], color=color)
            # plt.legend()
            plt.ylabel("Energy (MHz)")
            plt.xlabel("Time (ns)")
            # plt.title(f"{'All' if n is None else n}-particle Eigenenergies versus Time")
        return energies
    
    def time_dep_occupations(self, tlist, n, state_idx):
        '''Plot the occupation numbers of the n-particle eigenstates of the time-dependent Hamiltonian versus time.
        Args:
            n: total occupation number of the eigenstates to plot.
            num_states: maximum number of states to plot.'''
        
        occupations = []
        for i, Qsys in enumerate(self.time_dep_systems(tlist)):
            occupations.append(Qsys.occupations(n))

        occupations = np.array(occupations)
        # for i in range(occupations.shape[1]):
        plt.plot(tlist+0.005*tlist[-1]*0, occupations[:,state_idx])
        plt.legend()
        plt.ylabel("Occupation")
        plt.xlabel("Time (ns)")
        plt.title(f"{n}-particle Eigenstate Occupations versus Time")
        return occupations

    def sparse_diagonalize(self, n=None, num_states=10, anchor='top'):
        '''Sparse Lanczos top/bottom `num_states` eigenstates of H_static. If `n` is given,
        project onto the n-particle sector before diagonalizing (skipped if H_static was
        already built for that single sector).'''
        from scipy.sparse.linalg import eigsh
        H = self.H_static.to('CSR').data_as('csr_matrix')
        rh = getattr(self, 'Hamil_n', None)
        already_filtered = n is None or rh == n or (isinstance(rh, (list, tuple)) and list(rh) == [n])

        if already_filtered:
            H_target, sector_indices = H, None
        else:
            Ntot_diag = np.round(sum(op.diag() for op in self.num_ops)).astype(int)
            sector_indices = np.where(Ntot_diag == n)[0]
            H_target = H[sector_indices, :][:, sector_indices]

        evals, evecs = eigsh(H_target, k=num_states, which='SA' if anchor == 'bottom' else 'LA')
        order = np.argsort(evals)
        energies = evals[order] / _2PI

        if sector_indices is None:
            states = [qt.Qobj(evecs[:, i]) for i in order]
        else:
            D_full = H.shape[0]
            def embed(v):
                full = np.zeros(D_full, dtype=complex); full[sector_indices] = v; return qt.Qobj(full)
            states = [embed(evecs[:, i]) for i in order]
        return energies, states



    def diagonalize(self, n=None, optimized=False, cache_optimized=True):
        '''Diagonalize the static Hamiltonian, cache, optionally filter by particle number.

        Return type depends on `optimized`:
          optimized=False -> (energies, list_of_Qobj_eigstates)   [qutip path]
          optimized=True  -> (energies, evecs_matrix)             [scipy path]
        The matrix form has columns = eigenvectors and matches what scipy.linalg.eigh
        returns. exact_qsf / JWSpectrum take the matrix directly for fast matmul-based
        projections; callers that want Qobjs should leave optimized=False (or build them
        from the matrix on demand).

        optimized:  if False (default), use qutip's H_static.eigenstates() -- complex128
                    LAPACK, returns Qobj list. If True, take H_static.full(), drop the
                    imaginary part if numerically zero (real-symmetric LAPACK path),
                    cast to float32 for ~2x speedup, run scipy.linalg.eigh, then return
                    the eigenvectors as a complex128 (D x D) numpy matrix (columns = evecs).
                    Eigenvalues are float64 in both paths.
        cache_optimized: if True (default), store the optimized result in self._diag_cache.
                    If False, do the optimized eigh but DON'T cache (return only).
                    Useful for memory-tight one-shots. Ignored when optimized=False (qutip
                    path always caches).
        '''
        cache_is_matrix = (self._diagonalized
                           and isinstance(self._diag_cache[1], np.ndarray)
                           and self._diag_cache[1].dtype != object)
        # If the cache format doesn't match the requested return type, convert in-place
        # (cheap, O(D^2) memory traversal) instead of re-diagonalizing.
        if self._diagonalized and not optimized and cache_is_matrix:
            energies_cached, evecs_matrix = self._diag_cache
            ket_dims = [self.H_static.dims[0], [1] * len(self.H_static.dims[0])]
            qobj_list = [qt.Qobj(evecs_matrix[:, i], dims=ket_dims)
                         for i in range(evecs_matrix.shape[1])]
            self._diag_cache = (energies_cached, qobj_list)
            cache_is_matrix = False
        elif self._diagonalized and optimized and not cache_is_matrix:
            energies_cached, qobj_list = self._diag_cache
            evecs_matrix = np.column_stack([s.full().ravel() for s in qobj_list]).astype(np.complex128)
            self._diag_cache = (energies_cached, evecs_matrix)
            cache_is_matrix = True

        if optimized:
            import scipy.linalg as sla
            start = time()
            H_dense = self.H_static.full()
            real_symmetric = np.abs(H_dense.imag).max() < 1e-12
            if real_symmetric:
                H_for_eigh = H_dense.real.astype(np.float32)
                precision_tag = 'float32, real-symmetric'
            else:
                H_for_eigh = H_dense.astype(np.complex64)
                precision_tag = 'complex64, Hermitian'
            del H_dense
            evals, evecs = sla.eigh(H_for_eigh, driver='evd')
            del H_for_eigh
            # Cast eigenvalues to float64 / divide by 2pi (cyclic GHz convention).
            # Eigenvectors: keep as real float64 for real-symmetric H (saves a factor of
            # 2 in memory and avoids materializing complex temporaries downstream);
            # promote complex64 -> complex128 for the Hermitian case.
            energies = evals.astype(np.float64) / _2PI
            if real_symmetric:
                states = evecs.astype(np.float64)
            else:
                states = evecs.astype(np.complex128)
            if self.verbose:
                print(fr"Hamiltonian of shape {self.H_static.shape} took {time()-start:.1f}s to diagonalize ({precision_tag}).")
            if cache_optimized:
                self._diag_cache = (energies, states)
                self._diagonalized = True
                if hasattr(self, '_n_assignment'):
                    del self._n_assignment
        elif not self._diagonalized:
            start = time()
            evals, evecs = self.H_static.eigenstates()
            self._diag_cache = (evals / _2PI, evecs)
            self._diagonalized = True
            if self.verbose:
                print(fr"Hamiltonian of shape {self.H_static.shape} took {time()-start} seconds to diagonalize.")

        # Pull from cache unless we just ran an uncached optimized eigh (in which case
        # the local `energies` / `states` already hold the fresh result and the cache
        # wasn't updated).
        ran_uncached_fresh = (optimized and not cache_optimized and not cache_is_matrix)
        if not ran_uncached_fresh:
            energies, states = self._diag_cache

        if n is None:
            return energies, states

        # Distinguish the optimized path (numeric matrix, cols=eigvecs) from the qutip
        # path (object array of Qobj). np.ndarray covers both; check dtype too.
        is_matrix = isinstance(states, np.ndarray) and states.dtype != object

        # Particle-number assignment: cached once per Qsys (deterministic for fixed H).
        if not hasattr(self, '_n_assignment'):
            if is_matrix:
                # n_per_eigenstate = sum_j <psi_n | n_j_op | psi_n> = sum_j (|psi_n|^2 . n_j_diag)
                n_diag_total = sum(op.diag() for op in self.num_ops).real   # shape (D,)
                probs = np.abs(states)**2                                    # (D, D), cols=eigstates
                self._n_assignment = np.round(n_diag_total @ probs).astype(int)
            else:
                self._n_assignment = np.round(
                    [np.sum(qt.expect(self.num_ops, s)) for s in states]
                ).astype(int)
        mask = self._n_assignment == n

        if is_matrix:
            return energies[mask], states[:, mask]
        return energies[mask], np.array(states, dtype=object)[mask]

    def energies(self, n=None):
        '''returns: eigenenergies of the static Hamiltonian in units of GHz, where vacuum has E=0.
        Args:
            n:  if None, return all eigenstates.
                if int, return the n-particle eigenstates.'''
        return self.diagonalize(n)[0]

    def eigstates(self, n=None):
        '''Return eigenstates (Qobj) of the static Hamiltonian.
        Args:
            n:  if None, return all eigenstates.
                if int, return the n-particle eigenstates.
                (Eigenstates have definite particle number only under the RWA. If the RWA is not used, then particle occupations of
                eigenstates are rounded to the nearest integer.'''
        return self.diagonalize(n)[1]

    def dressed_state(self, state, index=None):
        '''Return the dressed state corresponding to a particular fock state.
        Args:
            fock: list of occupation numbers for each qubit. Ex: [1,0,0] for |100>
            index: optional, return indexth-most overlapping state
            '''
        if type(state) is not qt.Qobj:
            state = qt.fock(self.N,state)
        
        state = state.unit()
        number = np.round(np.sum(qt.expect(self.num_ops, state),0))
        # print(number)

        energies, states = self.diagonalize(number)
        overlaps = np.array([np.abs(eigstate.overlap(state)) for eigstate in states])

        if index is None:
            max_idx = np.argmax(overlaps)
        else:
            max_idx = np.argsort(overlaps)[-index]

        return states[max_idx], energies[max_idx]
    
    def Jhat(self, q1, q2, J_factor = False):
        '''Returns the current operator j_{q1->q2}. Natural units (no 2π factor)!!!
        Args: q1, q2: qubit indices (1-indexed)'''
        try:
            J_strength = self.couplings[(q1,q2)]
        except:
            J_strength = self.couplings[(q2,q1)]
        
        if not J_factor:
            J_strength = 1
        
        
        return 1j*(J_strength* self.ad[q1]*self.a[q2] - np.conjugate(J_strength) * self.ad[q2]*self.a[q1])
        
    def Jcorr(self, *args):
        '''Call as Jcorr((1,2),(3,4)) or Jcorr(1,2,3,4)'''
        if len(args) == 2:
            return self.Jhat(*args[0]) * self.Jhat(*args[1])
        elif len(args) == 4:
            return self.Jhat(args[0], args[1]) * self.Jhat(args[2], args[3])
        else:
            raise ValueError
    
    def KE(self, q1, q2, J_factor = False):
        '''Returns the kinetic energy operator for the coupling between qubits q1 and q2.
        Args: q1, q2: qubit indices (1-indexed)'''
        if not J_factor:
            J_strength = 1
        else:
            try:
                J_strength = self.couplings[(q1,q2)]
            except:
                J_strength = self.couplings[(q2,q1)]
        
        return J_strength * self.ad[q1]*self.a[q2] + np.conjugate(J_strength) * self.ad[q2]*self.a[q1]
    
    def BOI(self):
        op = 0
        for j in range(4,self.M, 2):
            op += self.KE(j-1, j)
            op -= self.KE(j+1, j)

        op = op / (self.M-4)
        return op

    def odlro(self, q1, q2):
        '''Off-diagonal long range order correlator: <a^dagger_q1 a_q2>'''
        return self.ad[q1]*self.a[q2]

    def coherence(self, q1, q2):
        '''another name for the odlro'''
        return self.odlro(q1,q2)

    def occupations(self, n=None, num_states=np.inf):
        '''Return the occupation numbers of the eigenstates with a given particle number.
        Args:
            n: total occupation number of the eigenstates to consider.
        '''
        if num_states == np.inf:
            num_states = len(self.eigstates(n))
        eigstates_n = self.eigstates(n)[:num_states] 
        return [qt.expect(self.num_ops, state) for state in eigstates_n]

    def plot_occupations(self, n, num_states=np.inf):
        '''Plot the occupation levels of a certain particle-state manifold of the static Hamiltonian.
        Args:
            n: total occupation number of the eigenstates to plot.
        '''
        occupations = self.occupations(n)
        Erange = range(0, min(len(occupations), num_states))
        qlist = range(1, self.M+1) # 1, 2 ,3
        for i in Erange:
            # plt.ylim(0,0.6)
            #color=(0.10588235294117647, 0.6196078431372549,0.4666666666666667))#
            idx = -1-i
            bars = plt.bar(qlist, occupations[idx], color= plt.rcParams['axes.prop_cycle'].by_key()['color'])
            for bar in bars:
                plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=12)
            plt.xticks(qlist)
            plt.xlabel("Qubit")
            plt.ylabel("Occupation")
            plt.title(f"State {i}, n={n}: E = {np.round(self.energies(n)[idx]*1000,1)} MHz")
            plt.show()

    
    def plot_occupation_spectrum(self, rho, title='', ax=None, tlist=None,
                                bar_halfwidth=0.35, min_lw=0.5, max_lw=4.0,
                                weight_floor=1e-4, wmax=None,
                                hlines=(), vlines=(),
                                backdrop_color='0.75', backdrop_lw=0.6, backdrop_alpha=0.8):
        '''(n_sys, E) barcode where each populated eigenstate is colored + thickened by its
        occupation weight. Unpopulated eigenstates show as faint gray backdrop bars.

        rho: single ket/oper OR list of them. If a list, a draggable ipywidgets slider
             selects which one to display (labelled by tlist if provided, else index).
        hlines/vlines: iterables of dicts with 'y' (or 'x'), 'color', 'ls', 'label'.'''
        from matplotlib.colors import Normalize
        # ---- Group eigenstates by particle number, cache once ----
        evals, evecs = self.H_static.eigenstates()
        N_op = sum(self.num_ops)
        ns   = np.array([int(round(float(np.real(qt.expect(N_op, v))))) for v in evecs])
        Es_MHz = np.array([float(np.real(e)) / _2PI * 1e3 for e in evals])
        per_n_energies = {n: Es_MHz[ns == n] for n in np.unique(ns)}
        # Overlaps for one state.
        def _occs_for(state):
            occs = np.array([float(np.real(qt.expect(v * v.dag(), state))) for v in evecs])
            return {n: occs[ns == n] for n in np.unique(ns)}

        rhos = rho if isinstance(rho, (list, tuple)) else [rho]
        occs_list = [_occs_for(r) for r in rhos]
        all_w = np.concatenate([np.concatenate(list(o.values())) for o in occs_list])
        if wmax is None:
            wmax = max(all_w.max(), weight_floor)
        norm = Normalize(vmin=0, vmax=wmax)
        cmap = plt.get_cmap('Reds')

        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for attr in ('header_visible', 'toolbar_visible', 'footer_visible'):
                if hasattr(fig.canvas, attr):
                    setattr(fig.canvas, attr, False)

        # Layer 1: bare-spectrum backdrop (drawn once).
        for n, Es in per_n_energies.items():
            ax.hlines(Es, n - bar_halfwidth, n + bar_halfwidth,
                      colors=backdrop_color, linewidth=backdrop_lw,
                      alpha=backdrop_alpha, zorder=1)

        # Layer 2: populated eigenstates, redrawn on slider change.
        active_collections = []
        def _draw(idx):
            for coll in active_collections:
                coll.remove()
            active_collections.clear()
            for n, Es in per_n_energies.items():
                ws = occs_list[idx][n]
                mask = ws >= weight_floor
                if not mask.any():
                    continue
                lws = min_lw + (max_lw - min_lw) * (ws[mask] / wmax)
                colors = cmap(norm(ws[mask]))
                coll = ax.hlines(Es[mask], n - bar_halfwidth, n + bar_halfwidth,
                                 colors=colors, linewidth=lws, alpha=0.95, zorder=2)
                active_collections.append(coll)
            if len(rhos) > 1:
                label = f't = {tlist[idx]:.1f} ns' if tlist is not None else f'index {idx}'
                ax.set_title(f'{title}  [{label}]' if title else label)
            else:
                ax.set_title(title)

        _draw(0)
        for v in vlines:
            ax.axvline(v['x'], color=v.get('color', 'C0'), ls=v.get('ls', ':'),
                       lw=0.8, alpha=0.5, label=v.get('label'))
        for h in hlines:
            ax.axhline(h['y'], color=h.get('color', 'k'), ls=h.get('ls', '--'),
                       lw=0.8, alpha=0.6, label=h.get('label'))
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        plt.colorbar(sm, ax=ax, label=r'$\langle E_k|\rho_\mathrm{sys}|E_k\rangle$')
        ax.set_xlabel('n_sys')
        ax.set_ylabel('Eigenenergy (MHz)')
        if hlines or vlines:
            ax.legend(loc='upper right', framealpha=0.8)

        if len(rhos) > 1:
            import ipywidgets as widgets
            from IPython.display import display
            slider = widgets.IntSlider(min=0, max=len(rhos)-1, value=0, description='t idx')
            def _on_change(change):
                _draw(change['new'])
                ax.figure.canvas.draw_idle()
            slider.observe(_on_change, names='value')
            display(slider)
        return ax

    def _solve(self, solver, psi0, tlist, plot=True, title=None, labels=None, e_ops=None, c_ops=None, ylabel=None, **kwargs):
        if e_ops is None:
            e_ops = self.num_ops
            ylabel = "Site occupation"
            if labels is None:
                labels = [f"Qubit {i+1}" for i in range(self.M)]
        elif labels is None:
            labels = [f'e_ops[{i}]' for i in range(len(e_ops))]
        if c_ops is None:
            c_ops = self.c_ops
        options = {"progress_bar": "tqdm", **kwargs.pop("options", {})}

        start = time()
        res = solver(self.H_time_dep, psi0.unit(), tlist, c_ops=c_ops, e_ops=e_ops, options=options, **kwargs)
        print(fr"{len(tlist)} time steps for {self.M} qubits and N={self.N} took {time()-start} seconds to simulate.")

        if plot:
            for i in range(len(res.expect)):
                plt.plot(tlist+0.005*tlist[-1]*i, res.expect[i], label=labels[i]) # (Offset tlist when plotting to see overlapping lines)
            if title is not None:
                plt.title(title)
            plt.xlabel("Time (ns)")
            plt.ylabel(ylabel)
            plt.legend()
        return res

    def mesolve(self, psi0, tlist, **kwargs):
        return self._solve(qt.mesolve, psi0, tlist, **kwargs)

    def mcsolve(self, psi0, tlist, **kwargs):
        return self._solve(qt.mcsolve, psi0, tlist, **kwargs)



    def statistics(self, observable, eigstate_n=None, eigstate_index=-1):
        '''Convenience function for quickly calling qt.measurement.measurement_statistics() on an eigenstate.'''
        stats = qt.measurement.measurement_statistics(self.eigstates(eigstate_n)[eigstate_index], observable)
        return stats[0], stats[2] # eigenvalues, probabilities
    
    def expect(self, observable, eigstate_n=None, eigstate_index=-1):
        '''Convenience function for quickly calling qt.expect() on an eigenstate.'''
        return qt.expect(observable, self.eigstates(eigstate_n)[eigstate_index])
    
    def ncorr(self, *args):
        '''Call as ncorr((1,2),(3,4)) or ncorr(1,2,3,4)'''
        if len(args) == 2:
            n1, n2 = args[0]
            n3, n4 = args[1]
        elif len(args) == 4:
            n1, n2, n3, n4 = args
        else:
            raise ValueError
        return (self.num_ops[n1-1]-self.num_ops[n2-1])*(self.num_ops[n3-1]-self.num_ops[n4-1])

    def ndiff(self, *args):
        '''Call as ncorrelator((1,2),(3,4)) or ncorrelator(1,2,3,4)'''
        if len(args) == 2:
            n1, n2 = args
        elif len(args) == 1:
            n1, n2 = args[0]
        else:
            raise ValueError
        return (self.num_ops[n1-1]-self.num_ops[n2-1])

    @reducible_Qobj
    def projector_0(self, qubit_num):
        '''Returns the projector |0><0| onto the vacuum of a specific site (1-indexed).'''
        _N = self.N[qubit_num-1]
        op_list = [qt.qeye(n) for n in self.N]
        op_list[qubit_num-1] = qt.fock_dm(_N, 0)
        return qt.tensor(*op_list)

    def projectors(self):
        projectors = [qt.measurement.measurement_statistics(self.eigstates()[-1], num_op)[1] for num_op in self.num_ops]
        projectors_1 = [proj[1] for proj in projectors] # Projectors onto |1>
        projectors_2 = [proj[2] for proj in projectors] # Projectors onto |2>
        return projectors_1, projectors_2

    def partition_compressed(self, eigstates):
        '''partitions between "compressed" and "not compressed" states, based on if there's higher total population in 1 or in 2'''
        projectors = [qt.measurement.measurement_statistics(eigstates[0], num_op)[1] for num_op in self.num_ops]
        projectors_1 = [proj[1] for proj in projectors] # Projectors onto |1>
        projectors_2 = [proj[2] for proj in projectors] # Projectors onto |2>

        mask = np.zeros(len(eigstates), dtype=bool)
        for j, eigstate in enumerate(eigstates):
            mask[j] = qt.expect(sum(projectors_2), eigstate) < 0.1
        
        return mask
    
    def eigstates_partitioned(self, n=None):
        '''Return eigenstates (Qobj) of the static Hamiltonian, partitioned into "compressed" and "not compressed" states.
        Args:
            n:  if None, return all eigenstates.
                if int, return the n-particle eigenstates.
                (Eigenstates have definite particle number only under the RWA. If the RWA is not used, then particle occupations of
                eigenstates are rounded to the nearest integer.'''
        eigstates_n = self.eigstates(n)
        mask = self.partition_compressed(eigstates_n)
        return eigstates_n[mask], eigstates_n[~mask]

class M_qubit_sys_reduced(M_qubit_sys):
    def __init__(self, w, U, couplings, time_deps={}, T1s=None, T2s=None, RWA=True, N=3, reduce_Hamil_to_n=None, verbose=True):
        '''Initializes an M-qubit system.
        args: w: list of M bare frequencies (GHz)
              U: list of M anharmonicities (GHz). time-dependence of U currently not supported.
              couplings: dict, {(i,j} : kij}, where i and j are qubit int labels (1-indexed) and kij is the coupling strength (GHz)
              time_deps: dict, {i or (i,j) : lambda t}, where the lambda gives a time-dependence (ns to GHz) for the particular qubit w or coupling kij
              T1s: list of M T1s (ns), or None. [1, None] -> qubit 2 has no decay.
              T2s: list of M T2s (ns), or None. [1, None] -> qubit 2 has no decay.
              RWA: Whether or not to take the rotating wave approximation
              N: int, number of Fock states. 3 is usually sufficient.
              reduce_Hamil_to_n: None or int. if int, reduce the Hamiltonian to the n-particle subspace.
        Attributes:
            n_ops:    list of M number operators, pass into e_ops
            H_static: non-time-dependent Hamiltonian, units of 2π/ns
            H_time_dep : time-dependent Hamiltonian, time units are ns
        '''
        super().__init__(w, U, couplings, time_deps, T1s, T2s, RWA, N, verbose)
        self.Hamil_n = reduce_Hamil_to_n
        occupation_list = sum(self.num_ops).diag()
        self.indices_n = np.nonzero(np.isin(occupation_list, reduce_Hamil_to_n))[0]
        
        self.reduce_Hamiltonian_to_num(reduce_Hamil_to_n)
        
        # Cannot do T1 since it's not particle conserving, but can do T2
        c_ops = []
        T1s = [None]*(1+self.M)
        # Implement dephasing
        T2s = [None]*self.M if T2s is None else T2s
        T2s = np.insert(T2s, 0, None) # So we can 1-index
        for j in range(1, self.M+1):
            if T2s[j] is not None:
                gamma = 1/T2s[j] - (1/(2*T1s[j]) if T1s[j] is not None else 0) # = 1/Tphi
                c_ops.append(np.sqrt(gamma/2)*2*self.num_ops[j-1]) #sqrt(gamma/2)*sigmaz, but sigmaz = 2*n - I, and I doesn't do anything in Lindblad
            
        self.c_ops = c_ops               


    # @lru_cache
    def extract_states(self, oper):
        if oper.isket:
            return qt.Qobj(oper.to("CSR").data_as("csr_matrix")[self.indices_n]).unit()
        return qt.Qobj(oper.to("CSR").data_as("csr_matrix")[self.indices_n, :][:, self.indices_n])
    
    def reduce_ket(self, ket):
        return qt.Qobj(ket.to("CSR").data_as("csr_matrix")[self.indices_n])
    def Jhat(self, q1, q2):
            return self.extract_states(super().Jhat(q1, q2))

    # def Jcorr(self, q1_q2, q3_q4):
    #     return self.extract_states(super().Jcorr(q1_q2, q3_q4))
    
    def BOI(self):
        return self.extract_states(super().BOI())
    
    def reduce_Hamiltonian_to_num(self, n):
        '''Reduce the Hamiltonians to be limited to the particular number subspace'''
        if self.verbose:
            print(f"Reduced {self.H_static.shape[0]}^2-dimensional subspace to a {len(self.indices_n)}^2-dimensional one.")
        
        self.H_static = self.extract_states(self.H_static)
        for j in range(len(self.H_time_dep)):
            if isinstance(self.H_time_dep[j], list):
                self.H_time_dep[j][0] = self.extract_states(self.H_time_dep[j][0])
            else:
                self.H_time_dep[j] = self.extract_states(self.H_time_dep[j])
        self.num_ops = [self.extract_states(num) for num in self.num_ops]
        self.n_ops = [None]+ self.num_ops
        # self.a = {i: self.extract_states(op) for i, op in self.a.items()}
        # self.ad = {i: self.extract_states(op) for i, op in self.ad.items()}

        self._diagonalized = False

    # Print a reduced qutip vector in ket form
    def ket_form_reduced(self, state):
        pass
        # Ns, dims = state.dims
        # assert all(d==1 for d in dims), "State must be a tensor of kets"
        # comp_basis = itertools.product(*(range(N) for N in Ns))
        
        # string = ""
        # first = True
        # for ijk in comp_basis:
        #     # print(Ns, ijk)
        #     overlap = state.overlap(qt.fock(Ns, list(ijk)))
        #     mag = np.abs(overlap)
        #     angle = np.angle(overlap)

        #     ## string components
        #     coeff_mag = f"√({Fraction(mag**2).limit_denominator()})" if not np.isclose(mag,1) else ""
        #     sign = (" " if not first else "") + ("- " if angle==np.pi else "+ " if not first else "")
        #     arg = "" if angle == np.pi or angle==0 else f"exp({Fraction(angle/np.pi).limit_denominator()}πi)"
            
        #     if not np.isclose(mag,0, atol=1e-5):
        #         first = False
        #         string += (f'{sign}{coeff_mag}{arg}|{"".join(str(i) for i in ijk)}>')
        # print(string)

    def ptrace_to_subsys(self, rho_reduced, subsys_reduced, sys_sites):
        '''Partial trace over bath sites, fully in reduced bases. Caches the sparse
        mapping per (subsys, sys_sites) pair; per-call cost is one sparse matvec.'''
        import scipy.sparse as sp
        key   = (id(subsys_reduced), tuple(sys_sites))
        cache = self.__dict__.setdefault('_ptrace_cache', {})

        if key not in cache or len(cache[key]) < 3:          # < 3: entry from before pos was cached
            # site s (1-indexed) → its stride in the flat M-site tensor index (row-major).
            bath  = [s for s in range(1, self.M + 1) if s not in sys_sites]
            strd  = [int(np.prod(self.N[s:])) for s in range(1, self.M + 1)]
            flat  = lambda sites, occs: occs.T @ np.array([strd[s - 1] for s in sites])

            # sys_f[k]  = sys contribution of subsys reduced-basis state k to the full flat index.
            # bath_f[b] = bath contribution of bath config b (all Fock configs of bath sites).
            sys_f  = flat(sys_sites, np.stack(np.unravel_index(
                        np.asarray(subsys_reduced.indices_n), [self.N[s-1] for s in sys_sites])))
            bath_f = flat(bath, np.indices([self.N[s-1] for s in bath]).reshape(len(bath), -1))

            # For each (k, b), find where the joint 8-site flat sits in self.indices_n (-1 if absent).
            lookup = np.full(int(np.prod(self.N)), -1, dtype=np.int64)
            lookup[np.asarray(self.indices_n)] = np.arange(len(self.indices_n))
            pos = lookup[sys_f[:, None] + bath_f[None, :]]                     # (D_sub, D_bath)

            # Build sparse T so that ρ_sys[k, k'] = Σ_b ρ_red[pos[k,b], pos[k',b]] for valid (i,j).
            D_sub, D_full = pos.shape[0], len(self.indices_n)
            k, kp, b = np.ix_(*[np.arange(n) for n in (D_sub, D_sub, pos.shape[1])])
            i, j     = np.broadcast_arrays(pos[k, b], pos[kp, b])          # full (D_sub, D_sub, D_bath)
            m        = (i >= 0) & (j >= 0)                                 # drop bath configs outside indices_n
            kk       = np.broadcast_to(k,  m.shape)[m]
            kkp      = np.broadcast_to(kp, m.shape)[m]
            rows     = kk * D_sub + kkp
            cols     = i[m] * D_full + j[m]
            cache[key] = (sp.csr_matrix((np.ones(m.sum()), (rows, cols)),
                                        shape=(D_sub**2, D_full**2)), D_sub, pos)

        T, D_sub, pos = cache[key]
        if rho_reduced.isket:
            # Pure state: ρ_sys = Ψ Ψ†, with Ψ[k, b] the amplitude of |sys k>|bath b>
            # (0 where the joint config is outside indices_n). D_sub×D_bath instead of D_full².
            v   = rho_reduced.full().ravel()
            Psi = np.where(pos >= 0, v[pos], 0)
            return qt.Qobj(Psi @ Psi.conj().T)
        return qt.Qobj((T @ rho_reduced.full().reshape(-1)).reshape(D_sub, D_sub))



# Print a qutip vector in ket form
def ket_form(state):
    Ns, dims = state.dims
    assert all(d==1 for d in dims), "State must be a tensor of kets"
    comp_basis = itertools.product(*(range(N) for N in Ns))
    
    string = ""
    first = True
    for ijk in comp_basis:
        # print(Ns, ijk)
        overlap = state.overlap(qt.fock(Ns, list(ijk)))
        mag = np.abs(overlap)
        angle = np.angle(overlap)

        ## string components
        coeff_mag = f"√({Fraction(mag**2).limit_denominator()})" if not np.isclose(mag,1) else ""
        sign = (" " if not first else "") + ("- " if angle==np.pi else "+ " if not first else "")
        arg = "" if angle == np.pi or angle==0 else f"exp({Fraction(angle/np.pi).limit_denominator()}πi)"
        
        if not np.isclose(mag**2,0, atol=1e-5):
            first = False
            string += (f'{sign}{coeff_mag}{arg}|{"".join(str(i) for i in ijk)}>')
    print(string)

