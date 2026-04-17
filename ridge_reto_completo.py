"""
TE3002B — Reto Ridge Regression (L2)
Reconocimiento de caras sintéticas — Versión completa según rúbrica
Inspirado en An, Liu & Venkatesh (2007) — Face Recognition Using KRR

Ejes cubiertos:
  Eje 2 — Programación: Acciones 8-18
  (Eje 1 requiere reporte escrito; Eje 3 requiere fotos reales)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# SEMILLA GLOBAL — primera celda ejecutable
SEED = 42
np.random.seed(SEED)
RNG  = np.random.default_rng(SEED)

# Constantes globales (sin magic numbers sueltos)
IMG_SIZE       = 32
N_IDENTIDADES  = 10
N_POR_IDENT    = 100
SIGMA_BASE     = 0.012
TEST_SIZE      = 0.20
N_ALPHAS       = 50
ALPHA_MIN      = 1e-4
ALPHA_MAX      = 1e4


# 1. PROTOTIPOS PARAMÉTRICOS (Acción 8)
# Cada fila = [cx_ojL, cy_ojL, cx_ojR, cy_ojR, r_ojo,
#              cx_nariz, cy_nariz, len_nariz,
#              cx_boca, cy_boca, w_boca, curv_boca]
PROTOTIPOS = np.array([
    [-0.20,  0.20,  0.20,  0.20, 0.06,  0.00, -0.02, 0.18,  0.00, -0.25, 0.22,  0.10],
    [-0.25,  0.22,  0.25,  0.22, 0.08,  0.00,  0.00, 0.22,  0.00, -0.28, 0.26, -0.10],
    [-0.15,  0.18,  0.15,  0.18, 0.05,  0.00, -0.05, 0.12,  0.00, -0.22, 0.18,  0.12],
    [-0.30,  0.25,  0.30,  0.25, 0.09,  0.00,  0.02, 0.20,  0.00, -0.30, 0.28,  0.00],
    [-0.18,  0.15,  0.22,  0.15, 0.06,  0.02, -0.04, 0.16, -0.02, -0.20, 0.20,  0.08],
    [-0.22,  0.28,  0.22,  0.28, 0.07,  0.00,  0.05, 0.25,  0.00, -0.32, 0.24, -0.05],
    [-0.28,  0.20,  0.28,  0.20, 0.10,  0.00, -0.08, 0.10,  0.00, -0.18, 0.30,  0.14],
    [-0.20,  0.25,  0.20,  0.25, 0.05,  0.00,  0.00, 0.20,  0.00, -0.26, 0.16, -0.12],
    [-0.24,  0.18,  0.24,  0.18, 0.08, -0.02, -0.03, 0.14,  0.02, -0.24, 0.22,  0.06],
    [-0.16,  0.22,  0.16,  0.22, 0.06,  0.00,  0.04, 0.18,  0.00, -0.28, 0.20, -0.08],
])


# 2. FUNCIÓN DE RASTERIZACIÓN (Acción 9)
def rasterizar_cara(params, size=IMG_SIZE):
    """
    Convierte un vector de 12 parámetros geométricos en imagen rasterizada.

    Parameters
    ----------
    params : np.ndarray, shape (12,)
        [cx_ojL, cy_ojL, cx_ojR, cy_ojR, r_ojo,
         cx_nariz, cy_nariz, len_nariz,
         cx_boca, cy_boca, w_boca, curv_boca]
        Coordenadas normalizadas en [-0.5, 0.5].
    size : int
        Resolución de la imagen cuadrada de salida (píxeles).

    Returns
    -------
    img : np.ndarray, shape (size, size), valores en [0, 1]
    """
    img = np.zeros((size, size))
    ys, xs = np.mgrid[0:size, 0:size] / (size - 1) - 0.5
    ys = -ys  # positivo = arriba

    # Óvalo facial
    img[((xs / 0.40)**2 + (ys / 0.48)**2) < 1.0] = 0.25

    # Dos ojos
    for cx, cy in [(params[0], params[1]), (params[2], params[3])]:
        img[(xs - cx)**2 + (ys - cy)**2 < params[4]**2] = 1.0

    # Nariz (línea vertical)
    img[(np.abs(xs - params[5]) < 0.015) &
        (ys < params[6]) &
        (ys > params[6] - params[7])] = 0.85

    # Boca (parábola)
    x_rel     = xs - params[8]
    y_parab   = params[9] + params[11] * (x_rel / (params[10] / 2))**2
    img[(np.abs(x_rel) < params[10] / 2) &
        (np.abs(ys - y_parab) < 0.018)] = 1.0

    return img


# 3. GENERACIÓN DEL DATASET (Acción 8)
def generar_dataset(n_identidades=N_IDENTIDADES,
                    n_por_ident=N_POR_IDENT,
                    sigma=SIGMA_BASE,
                    seed=SEED):
    """
    Genera el dataset sintético completo con ruido gaussiano.

    Parameters
    ----------
    n_identidades : int   — número de clases
    n_por_ident   : int   — imágenes por clase
    sigma         : float — desviación estándar del ruido en parámetros
    seed          : int   — semilla para reproducibilidad

    Returns
    -------
    X : np.ndarray, shape (n_total, IMG_SIZE**2)
    y : np.ndarray, shape (n_total,), dtype int
    """
    rng = np.random.default_rng(seed)
    X_lista, y_lista = [], []
    for identidad in range(n_identidades):
        base = PROTOTIPOS[identidad]
        for _ in range(n_por_ident):
            params = base + rng.normal(0, sigma, size=base.shape)
            X_lista.append(rasterizar_cara(params).ravel())
            y_lista.append(identidad)
    return np.array(X_lista), np.array(y_lista)


print("Generando dataset...")
X, y = generar_dataset()
print(f"  X.shape = {X.shape}   y.shape = {y.shape}")


# 4. SÍMPLEX REGULAR EN R^(m-1)
def construir_simplex(m):
    """
    Construye los m vértices de un símplex regular en R^(m-1).

    Los vértices son equidistantes, garantizando máxima simetría
    entre clases. Ventaja sobre one-hot: ninguna clase privilegiada.

    Parameters
    ----------
    m : int — número de clases

    Returns
    -------
    T : np.ndarray, shape (m, m-1)
    """
    T = np.zeros((m, m - 1))
    T[0, 0] = 1.0
    for i in range(1, m):
        T[i, 0] = -1.0 / (m - 1)
    for k in range(1, m - 1):
        T[k, k] = np.sqrt(1.0 - np.sum(T[k, :k]**2))
        for i in range(k + 1, m):
            T[i, k] = -T[k, k] / (m - k - 1)
    return T


T_simplex = construir_simplex(N_IDENTIDADES)
print(f"\nSímplex regular: {T_simplex.shape}")
print(f"  ||T0-T1|| = {np.linalg.norm(T_simplex[0]-T_simplex[1]):.4f}  (deben ser iguales)")
print(f"  ||T3-T7|| = {np.linalg.norm(T_simplex[3]-T_simplex[7]):.4f}")


# 5. PARTICIÓN Y ESTANDARIZACIÓN (Acción 10)
Y_simplex = T_simplex[y]   # targets del símplex

X_tr, X_te, Y_tr, Y_te, y_tr, y_te = train_test_split(
    X, Y_simplex, y,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=y
)

# CRÍTICO: mu y sd SOLO sobre entrenamiento
mu_tr = X_tr.mean(axis=0)
sd_tr = X_tr.std(axis=0) + 1e-8

Xn_tr = (X_tr - mu_tr) / sd_tr   # normalizar train
Xn_te = (X_te - mu_tr) / sd_tr   # misma transformación en test

print(f"\nTrain: {Xn_tr.shape[0]} imgs  |  Test: {Xn_te.shape[0]} imgs")


# 6. RIDGE MANUAL CON np.linalg.solve (Acción 11)
def entrenar_ridge(X_train, Y_train, alpha):
    """
    Calcula coeficientes Ridge multivariados manualmente.

    Implementa B = (X^T X + alpha * I)^{-1} X^T Y
    usando np.linalg.solve (más estable que invertir directamente).

    Parameters
    ----------
    X_train : np.ndarray, shape (n, p)
    Y_train : np.ndarray, shape (n, k)
    alpha   : float — regularización L2

    Returns
    -------
    B : np.ndarray, shape (p, k)
    """
    p = X_train.shape[1]
    A = X_train.T @ X_train + alpha * np.eye(p)
    b = X_train.T @ Y_train
    return np.linalg.solve(A, b)


def predecir_clase(X, B, vertices):
    """
    Clasifica por distancia mínima al vértice del símplex más cercano.

    Parameters
    ----------
    X        : np.ndarray, shape (n, p)
    B        : np.ndarray, shape (p, k)
    vertices : np.ndarray, shape (m, k)

    Returns
    -------
    clases : np.ndarray, shape (n,)
    """
    Y_hat = X @ B
    dists = np.linalg.norm(Y_hat[:, None, :] - vertices[None, :, :], axis=2)
    return np.argmin(dists, axis=1)


# 7. BARRIDO DE ALPHAS — Ridge Path y MSE vs α (Acciones 11, 13, 14)
alphas     = np.logspace(np.log10(ALPHA_MIN), np.log10(ALPHA_MAX), N_ALPHAS)
mse_vals   = np.zeros(N_ALPHAS)
acc_vals   = np.zeros(N_ALPHAS)
coefs_path = []

print("\nBarriendo alphas...")
for idx, alpha in enumerate(alphas):
    B = entrenar_ridge(Xn_tr, Y_tr, alpha)
    coefs_path.append(B[:, 0])

    Y_hat_te       = Xn_te @ B
    mse_vals[idx]  = np.mean((Y_te - Y_hat_te)**2)
    acc_vals[idx]  = accuracy_score(y_te, predecir_clase(Xn_te, B, T_simplex))

coefs_path    = np.array(coefs_path)
alpha_opt_idx = np.argmin(mse_vals)
alpha_opt     = alphas[alpha_opt_idx]
print(f"  α* = {alpha_opt:.4f}  |  MSE* = {mse_vals[alpha_opt_idx]:.6f}")


# 8. MODELO FINAL CON ALPHA ÓPTIMO (Acción 12)
B_opt     = entrenar_ridge(Xn_tr, Y_tr, alpha_opt)
y_pred_tr = predecir_clase(Xn_tr, B_opt, T_simplex)
y_pred_te = predecir_clase(Xn_te, B_opt, T_simplex)

acc_tr = accuracy_score(y_tr, y_pred_tr)
acc_te = accuracy_score(y_te, y_pred_te)
print(f"\n>>> Accuracy entrenamiento : {acc_tr * 100:.2f}%")
print(f">>> Accuracy prueba        : {acc_te * 100:.2f}%")


# 9. VISUALIZACIONES

# Fig 1 — Prototipos
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(rasterizar_cara(PROTOTIPOS[i]), cmap="gray_r")
    ax.set_title(f"Identidad {i}", fontsize=10)
    ax.axis("off")
plt.suptitle("Las 10 identidades prototípicas", fontweight="bold")
plt.tight_layout()
plt.savefig("fig1_prototipos.png", dpi=120)
plt.close()

# Fig 2 — Variabilidad intra-clase
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for ax in axes.flat:
    img = rasterizar_cara(PROTOTIPOS[3] + RNG.normal(0, SIGMA_BASE, 12))
    ax.imshow(img, cmap="gray_r"); ax.axis("off")
plt.suptitle(f"Variantes ruidosas de identidad 3 (σ={SIGMA_BASE})", fontweight="bold")
plt.tight_layout()
plt.savefig("fig2_variantes.png", dpi=120)
plt.close()

# Fig 3 — Ridge Path (Acción 13)
fig, ax = plt.subplots(figsize=(10, 5))
indices_muestra = np.linspace(0, coefs_path.shape[1] - 1, 30, dtype=int)
for j in indices_muestra:
    ax.semilogx(alphas, coefs_path[:, j], lw=0.9, alpha=0.7)
ax.axvline(alpha_opt, color="orange", ls="--", lw=2, label=f"α* = {alpha_opt:.4f}")
ax.set_xlabel("α (escala log)"); ax.set_ylabel("Coeficientes")
ax.set_title("Ridge Path — Encogimiento de coeficientes", fontweight="bold")
ax.legend(); plt.tight_layout()
plt.savefig("fig3_ridge_path.png", dpi=120)
plt.close()

# Fig 4 — MSE vs α (Acción 14)
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogx(alphas, mse_vals, color="teal", lw=2, label="MSE (test)")
ax.axvline(alpha_opt, color="orange", ls="--", lw=2, label=f"α* = {alpha_opt:.4f}")
ax.annotate(f"MSE mín\n{mse_vals[alpha_opt_idx]:.5f}",
            xy=(alpha_opt, mse_vals[alpha_opt_idx]),
            xytext=(alpha_opt * 8, mse_vals[alpha_opt_idx] + 0.002),
            arrowprops=dict(arrowstyle="->"), fontsize=9)
ax.set_xlabel("α (escala log)"); ax.set_ylabel("MSE en test")
ax.set_title("MSE vs α — Selección del hiperparámetro", fontweight="bold")
ax.legend(); plt.tight_layout()
plt.savefig("fig4_mse_alpha.png", dpi=120)
plt.close()

# Fig 5 — Matriz de confusión con recall por fila (Acción 15)
cm      = confusion_matrix(y_te, y_pred_te)
cm_pct  = cm / cm.sum(axis=1, keepdims=True) * 100

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(N_IDENTIDADES)); ax.set_yticks(range(N_IDENTIDADES))
ax.set_xlabel("Identidad predicha"); ax.set_ylabel("Identidad real")
ax.set_title(f"Matriz de confusión — Recall por fila  (acc={acc_te*100:.1f}%)",
             fontweight="bold")
for i in range(N_IDENTIDADES):
    for j in range(N_IDENTIDADES):
        color = "white" if cm_pct[i, j] > 50 else "black"
        ax.text(j, i, f"{cm_pct[i,j]:.0f}%", ha="center", va="center",
                fontsize=9, color=color, fontweight="bold")
plt.colorbar(im, ax=ax, label="Recall (%)")
plt.tight_layout()
plt.savefig("fig5_confusion.png", dpi=120)
plt.close()

# Analizar par más confundido
cm_sin_diagonal = cm_pct.copy(); np.fill_diagonal(cm_sin_diagonal, 0)
i_max, j_max = np.unravel_index(np.argmax(cm_sin_diagonal), cm_sin_diagonal.shape)
print(f"\nPar más confundido: {i_max} → {j_max}  ({cm_sin_diagonal[i_max,j_max]:.1f}%)")
print("  Posible causa: parámetros geométricos similares entre ambas identidades.")

# Fig 6 — Aciertos y errores (Acción 16)
n_mostrar = 12
idx_muestra = RNG.choice(len(Xn_te), n_mostrar, replace=False)
fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for ax, idx in zip(axes.flat, idx_muestra):
    real, pred = y_te[idx], y_pred_te[idx]
    ax.imshow(Xn_te[idx].reshape(IMG_SIZE, IMG_SIZE), cmap="gray_r")
    ax.set_title(f"Real {real}\nPred {pred}",
                 color="green" if real == pred else "red", fontsize=9)
    ax.axis("off")
plt.suptitle("Resultados en test (verde=acierto, rojo=error)", fontweight="bold")
plt.tight_layout()
plt.savefig("fig6_aciertos_errores.png", dpi=120)
plt.close()


# 10. EXPERIMENTO SENSIBILIDAD AL RUIDO (Acción 17)
sigmas_exp   = [0.005, 0.010, 0.020, 0.050, 0.100]
acc_vs_sigma = []

print("\nExperimento de sensibilidad al ruido...")
for sigma in sigmas_exp:
    X_s, y_s = generar_dataset(sigma=sigma, seed=SEED)
    Y_s = T_simplex[y_s]
    Xs_tr, Xs_te, Ys_tr, Ys_te, ys_tr, ys_te = train_test_split(
        X_s, Y_s, y_s, test_size=TEST_SIZE, random_state=SEED, stratify=y_s
    )
    mu_s  = Xs_tr.mean(axis=0); sd_s = Xs_tr.std(axis=0) + 1e-8
    Xs_tr = (Xs_tr - mu_s) / sd_s; Xs_te = (Xs_te - mu_s) / sd_s
    B_s   = entrenar_ridge(Xs_tr, Ys_tr, alpha_opt)   # α* fijo
    acc_s = accuracy_score(ys_te, predecir_clase(Xs_te, B_s, T_simplex))
    acc_vs_sigma.append(acc_s)
    print(f"  σ = {sigma:.3f}  →  accuracy = {acc_s * 100:.2f}%")

fig, ax = plt.subplots(figsize=(8, 4))
acc_pct = [a * 100 for a in acc_vs_sigma]
ax.plot(sigmas_exp, acc_pct, marker="o", color="steelblue", lw=2, ms=8)
for sx, ay in zip(sigmas_exp, acc_pct):
    ax.annotate(f"{ay:.1f}%", xy=(sx, ay), xytext=(sx, ay + 1.5),
                ha="center", fontsize=9)
ax.set_xlabel("Nivel de ruido σ"); ax.set_ylabel("Accuracy en test (%)")
ax.set_title(f"Sensibilidad al ruido — α* = {alpha_opt:.4f} fijo", fontweight="bold")
ax.set_ylim(0, 108); plt.tight_layout()
plt.savefig("fig7_sensibilidad_ruido.png", dpi=120)
plt.close()


# RESUMEN FINAL
print("\n" + "=" * 60)
print("RESUMEN DEL RETO")
print("=" * 60)
print(f"  Dataset    : {X.shape[0]} imgs | {X.shape[1]} features (32x32)")
print(f"  Alpha opt. : {alpha_opt:.4f}")
print(f"  Acc. train : {acc_tr * 100:.2f}%")
print(f"  Acc. test  : {acc_te * 100:.2f}%")
print("=" * 60)
