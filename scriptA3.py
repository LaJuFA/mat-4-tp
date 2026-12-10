# scriptA3 (versión corregida) - Descenso del gradiente para la regresión múltiple de B.5
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("Steel_industry_data.csv", encoding="utf-8-sig")
cols = ["Lagging_Current_Reactive.Power_kVarh", "Leading_Current_Reactive_Power_kVarh",
        "Lagging_Current_Power_Factor", "NSM"]
y = df["Usage_kWh"].values
Xr = df[cols].values.astype(float)
n = len(y)

# ---------- Solución exacta (ecuaciones normales, igual que B.5) ----------
X = np.column_stack([np.ones(n), Xr])                 # 35040 x 5 (primera columna de unos)
b_exacta = np.linalg.solve(X.T @ X, X.T @ y)
SCE = ((y - X @ b_exacta) ** 2).sum()
f_min = SCE / (2 * n)                                  # f* = SCE/(2n)
print("b exacta:", b_exacta, " f* =", f_min, " SCE =", SCE)

# ---------- Cota teórica de alfa: alfa < 2 / lambda_max(H), con H = X^T X / n ----------
lam_raw = np.linalg.eigvalsh(X.T @ X / n)
print("sin normalizar: lambda_max =", lam_raw.max(), " alfa_max =", 2 / lam_raw.max(),
      " cond =", lam_raw.max() / lam_raw.min())

# ---------- Normalización (estandarización de las 4 variables; y NO se estandariza) ----------
mu, s = Xr.mean(axis=0), Xr.std(axis=0)
Z = np.column_stack([np.ones(n), (Xr - mu) / s])
H = Z.T @ Z / n
lam = np.linalg.eigvalsh(H)
print("normalizado: autovalores =", lam, " alfa_max =", 2 / lam.max(),
      " alfa_optimo =", 2 / (lam.max() + lam.min()), " cond =", lam.max() / lam.min())

f = lambda b: ((y - Z @ b) ** 2).sum() / (2 * n)       # f(b) = SCE/(2n)
grad = lambda b: Z.T @ (Z @ b - y) / n                 # gradiente de f

def desnormalizar(b):                                  # vuelve a las unidades originales
    bj = b[1:] / s
    return np.concatenate([[b[0] - (bj * mu).sum()], bj])

def descenso(alfa, tol=1e-10, max_it=20000, f_abort=1e8):
    b = np.zeros(5)                                    # b(0) = 0
    hist = [f(b)]
    for k in range(1, max_it + 1):
        b = b - alfa * grad(b)                         # b(k+1) = b(k) - alfa * grad f(b(k))
        hist.append(f(b))
        if not np.isfinite(hist[-1]) or hist[-1] > f_abort:
            return b, np.array(hist), k, "divergió (se aborta: f > 1e8)"
        if abs(hist[-1] - hist[-2]) < tol:
            return b, np.array(hist), k, "|f(k+1)-f(k)| < tol"
    return b, np.array(hist), max_it, "tope de iteraciones"

# ---------- Tabla con varias tasas ----------
print("\nalfa | iteraciones | motivo | f final | f - f* | máx |dif| con la exacta")
for a in [1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.89, 1.0, 1.1]:
    b, h, k, why = descenso(a)
    bo = desnormalizar(b)
    print(f"{a:<7} {k:>6}  {why:<30} f={h[-1]:.6f}  f-f*={h[-1]-f_min:.3e}  dif={np.abs(bo-b_exacta).max():.3e}")

# ---------- Las tres tasas del gráfico ----------
ALFAS = {1e-4: "α = 0,0001 (demasiado pequeña)", 0.89: "α = 0,89 (adecuada)", 1.1: "α = 1,1 (diverge)"}
plt.figure(figsize=(8, 5))
for a, etiqueta in ALFAS.items():
    b, h, k, why = descenso(a)
    plt.plot(np.arange(len(h)), np.maximum(h - f_min, 1e-16), label=etiqueta)
plt.xscale("log"); plt.yscale("log")
plt.xlabel("Iteración k (escala log)"); plt.ylabel("f(b⁽ᵏ⁾) − f*   (escala log)")
plt.title("Descenso del gradiente: f − f* según la tasa de aprendizaje")
plt.grid(alpha=0.3, which="both"); plt.legend()
plt.tight_layout(); plt.savefig("figA3.png", dpi=200)

# ---------- Comparación con la exacta (alfa adecuada) ----------
b, h, k, why = descenso(0.89)
bo = desnormalizar(b)
print("\nalfa = 0,89:", k, "iteraciones;", why)
for j in range(5):
    print(f"b{j}: exacta {b_exacta[j]:.8f}  GD {bo[j]:.8f}  dif {bo[j]-b_exacta[j]:+.3e}  rel {(bo[j]-b_exacta[j])/b_exacta[j]:+.2e}")
SCE_gd = ((y - X @ bo) ** 2).sum(); STC = ((y - y.mean()) ** 2).sum()
print("R2 =", 1 - SCE_gd / STC, " R2 ajustado =", 1 - (SCE_gd / (n - 5)) / (STC / (n - 1)))

# ---------- ¿Por qué hay diferencias? Efecto de la tolerancia ----------
print("\ntol | iteraciones | f - f* | máx |dif| con la exacta   (alfa = 0,89)")
for tol in [1e-6, 1e-8, 1e-10, 1e-12, 1e-14]:
    b, h, k, why = descenso(0.89, tol=tol, max_it=200000)
    print(f"{tol:.0e} {k:>5}  {h[-1]-f_min:.2e}  {np.abs(desnormalizar(b)-b_exacta).max():.2e}")