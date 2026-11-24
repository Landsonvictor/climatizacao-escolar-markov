"""Tempos de primeira chegada em TODOS os estados: 1-swap vs adaptativo beta=0.90.

Uso, a partir da raiz do repositório:
    python scripts/analisar_hitting_time_global.py

Entradas: data/cenario_misto_climatizacao_2025.csv e
          results/validacao_beta090_30_casos.csv (checagem obrigatória).
Saídas novas: results/hitting_global_beta090_30_instancias.csv,
             results/hitting_global_beta090_estados.csv,
             results/hitting_global_beta090_resumo.csv.

Não modifica os dados, algoritmos históricos ou saídas anteriores.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from comparar_operadores_swap_markov import instance, kernel
from validacao_independente_markov import sample_holdout, SEED_HOLDOUT

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
BETA = 0.90


def make_transition(states, trans):
    ids = {state: i for i, state in enumerate(states)}
    r, c, v = [], [], []
    for s in states:
        assert abs(sum(trans[s].values()) - 1) < 1e-10
        for t, p in trans[s].items():
            assert t in ids and p >= -1e-12
            if p:
                r.append(ids[s]); c.append(ids[t]); v.append(p)
    return coo_matrix((v, (r, c)), shape=(len(states), len(states))).tocsr()


def stationary(P):
    m = P.shape[0]
    if m == 1:
        return np.ones(1), 0.0
    A = (P.T - eye(m, format='csr')).tolil()
    A[-1, :] = np.ones(m)
    b = np.zeros(m); b[-1] = 1.0
    pi = np.asarray(spsolve(A.tocsc(), b)).reshape(-1)
    err = float(np.max(np.abs(P.T @ pi - pi)))
    assert np.min(pi) > -1e-8 and abs(pi.sum() - 1) < 1e-8 and err < 1e-8
    return pi, err


def all_hitting_times(P, states, target):
    """Solve (I-Q)h=1, h(target)=0, using the original non-absorbing kernel."""
    ix = [i for i, s in enumerate(states) if s not in target]
    h = np.zeros(len(states), dtype=float)
    if not ix:
        return h, 0.0
    Q = P[ix, :][:, ix]
    A = eye(len(ix), format='csr') - Q
    vals = np.asarray(spsolve(A.tocsc(), np.ones(len(ix)))).reshape(-1)
    h[ix] = vals
    residual = float(np.max(np.abs(A @ vals - np.ones(len(ix)))))
    assert np.isfinite(h).all() and h.min() > -1e-7 and residual < 1e-7, (residual, len(ix))
    return h, residual


def main():
    source = DATA / 'cenario_misto_climatizacao_2025.csv'
    reference_file = RESULTS / 'validacao_beta090_30_casos.csv'
    if not source.is_file() or not reference_file.is_file():
        raise FileNotFoundError(f'Necessários: {source} e {reference_file}')
    df = pd.read_csv(source, dtype={'codigo_escola': str}).sort_values('codigo_escola').reset_index(drop=True)
    reference = pd.read_csv(reference_file)
    rows, detail = [], []
    for n in (8, 10, 12):
        for rep in range(10):
            sub, budget = sample_holdout(df, n, rep)
            _, k, states, target, start = instance(sub, budget)
            one = kernel(states, n, k, 1)
            two = kernel(states, n, k, 2)
            mats = sub.matriculas.to_numpy(dtype=int)
            value = {s: sum(int(mats[i]) for i in range(n) if (s >> i) & 1) for s in states}
            trigger = {s: not any(t != s and p > 0 and value[t] > value[s] for t, p in one[s].items()) for s in states}
            adapt = {
                s: {t: (1 - (BETA if trigger[s] else 0)) * one[s].get(t, 0.0)
                        + (BETA if trigger[s] else 0) * two[s].get(t, 0.0)
                    for t in one[s].keys() | two[s].keys()}
                for s in states
            }
            P1, PA = make_transition(states, one), make_transition(states, adapt)
            pi1, err1 = stationary(P1)
            pia, erra = stationary(PA)
            h1, res1 = all_hitting_times(P1, states, target)
            ha, resa = all_hitting_times(PA, states, target)
            assert np.allclose(pi1, 1 / len(states), atol=1e-8)
            start_idx = states.index(start)
            rr = reference[(reference.n == n) & (reference.rep == rep + 1)]
            assert len(rr) == 1, (n, rep)
            rr = rr.iloc[0]
            assert np.isclose(h1[start_idx], rr.tempo_1swap, atol=1e-6, rtol=1e-8)
            assert np.isclose(ha[start_idx], rr.tempo_adaptativo, atol=1e-6, rtol=1e-8)
            rows.append(dict(
                n=n, rep=rep + 1, seed=SEED_HOLDOUT + 1000*n + rep,
                budget=budget, k=k, estados=len(states), n_otimos=len(target),
                inicio_otimo=bool(start in target), estados_transitorios=len(states)-len(target),
                media_uniforme_1swap=float(h1.mean()), media_uniforme_adaptativo=float(ha.mean()),
                delta_media_uniforme=float(h1.mean()-ha.mean()),
                pior_caso_1swap=float(h1.max()), pior_caso_adaptativo=float(ha.max()),
                delta_pior_caso=float(h1.max()-ha.max()),
                media_pi1_h1=float(pi1 @ h1), media_pia_ha=float(pia @ ha),
                delta_media_estacionaria=float(pi1@h1 - pia@ha),
                hitting_inicial_1swap=float(h1[start_idx]), hitting_inicial_adaptativo=float(ha[start_idx]),
                delta_hitting_inicial=float(h1[start_idx]-ha[start_idx]),
                massa_otima_1swap=float(sum(pi1[i] for i, s in enumerate(states) if s in target)),
                massa_otima_adaptativo=float(sum(pia[i] for i, s in enumerate(states) if s in target)),
                erro_estacionariedade_max=max(err1, erra), residuo_hitting_max=max(res1, resa)
            ))
            for i, s in enumerate(states):
                detail.append(dict(n=n, rep=rep+1, estado=s, otimo=s in target,
                                   inicio=s == start, h_1swap=float(h1[i]), h_adaptativo=float(ha[i]),
                                   pi_1swap=float(pi1[i]), pi_adaptativo=float(pia[i])))
        print(f'Calculadas 10 instancias: n={n}', flush=True)
    table = pd.DataFrame(rows)
    per_state = pd.DataFrame(detail)
    summary = []
    for group, d in [(str(n), g) for n, g in table.groupby('n')] + [('total', table)]:
        summary.append(dict(
            grupo=group, instancias=len(d), degeneradas_estado_unico=int((d.estados == 1).sum()),
            inicio_ja_otimo=int(d.inicio_otimo.sum()),
            melhor_media_uniforme=int((d.delta_media_uniforme > 1e-7).sum()),
            pior_media_uniforme=int((d.delta_media_uniforme < -1e-7).sum()),
            empate_media_uniforme=int((d.delta_media_uniforme.abs() <= 1e-7).sum()),
            melhor_pior_caso=int((d.delta_pior_caso > 1e-7).sum()),
            pior_pior_caso=int((d.delta_pior_caso < -1e-7).sum()),
            empate_pior_caso=int((d.delta_pior_caso.abs() <= 1e-7).sum()),
            melhor_media_pi=int((d.delta_media_estacionaria > 1e-7).sum()),
            pior_media_pi=int((d.delta_media_estacionaria < -1e-7).sum()),
            empate_media_pi=int((d.delta_media_estacionaria.abs() <= 1e-7).sum()),
            media_delta_uniforme=float(d.delta_media_uniforme.mean()),
            media_delta_pior_caso=float(d.delta_pior_caso.mean()),
            media_delta_pi=float(d.delta_media_estacionaria.mean()),
            max_residuo_hitting=float(d.residuo_hitting_max.max()),
            max_erro_estacionariedade=float(d.erro_estacionariedade_max.max()),
        ))
    summary = pd.DataFrame(summary)
    for file in ('hitting_global_beta090_30_instancias.csv', 'hitting_global_beta090_estados.csv', 'hitting_global_beta090_resumo.csv'):
        if (RESULTS / file).exists():
            raise FileExistsError(f'Recusa sobrescrever: {RESULTS / file}')
    table.to_csv(RESULTS / 'hitting_global_beta090_30_instancias.csv', index=False)
    per_state.to_csv(RESULTS / 'hitting_global_beta090_estados.csv', index=False)
    summary.to_csv(RESULTS / 'hitting_global_beta090_resumo.csv', index=False)
    print(summary.to_string(index=False))
    print('\nCruzamento deltas uniformes x deltas do inicio:')
    print(pd.crosstab(np.sign(np.round(table.delta_media_uniforme, 7)),
                      np.sign(np.round(table.delta_hitting_inicial, 7))).to_string())
    print('\nCasos com massa estacionaria maior nos otimos e hitting inicial pior:')
    print(table[(table.massa_otima_adaptativo > table.massa_otima_1swap + 1e-8) &
                (table.delta_hitting_inicial < -1e-7)][['n', 'rep', 'delta_hitting_inicial']].to_string(index=False))

if __name__ == '__main__':
    main()
