# Agregado a scriptA1.py: métricas de ajuste y gráfico con TODOS los datos + promedios horarios
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("Steel_industry_data.csv", encoding="utf-8-sig")
y = df["Usage_kWh"].values; x = df["NSM"].values.astype(float); n = len(y)

# Ajuste cuadrático con las 35 040 filas
X2 = np.column_stack([np.ones(n), x, x**2])
b = np.linalg.lstsq(X2, y, rcond=None)[0]
print("β̂ parábola:", b)
print("en horas (h = NSM/3600): β̂1·3600 =", b[1]*3600, " β̂2·3600² =", b[2]*3600**2)

# Ajuste lineal con las 35 040 filas
X1 = np.column_stack([np.ones(n), x]); bl = np.linalg.lstsq(X1, y, rcond=None)[0]
print("β̂ recta:", bl, " pendiente por hora:", bl[1]*3600)

# Comparación de modelos sobre las 35 040 observaciones
STC = ((y - y.mean())**2).sum()
for nombre, Xm, bm, p in [("parábola", X2, b, 3), ("recta", X1, bl, 2)]:
    SCE = ((y - Xm @ bm)**2).sum()
    R2 = 1 - SCE/STC; R2aj = 1 - (SCE/(n-p))/(STC/(n-1))
    print(f"{nombre}: SCE={SCE:,.0f}  R²={R2:.4f}  R² ajustado={R2aj:.4f}  error típico √(SCE/n)={np.sqrt(SCE/n):.2f} kWh")
print("desvío de y (referencia) =", y.std())

# Punto crítico y derivadas (coeficientes SIN redondear)
xc = -b[1]/(2*b[2]); print("x* =", xc, "s =", xc/3600, "h; ŷ(x*) =", b[0]+b[1]*xc+b[2]*xc**2)
for xx in (0, 85500): print("ŷ'(", xx, ") =", b[1]+2*b[2]*xx, " ->", (b[1]+2*b[2]*xx)*3600, "kWh/h")
print("ŷ'' =", 2*b[2], " ->", 2*b[2]*3600**2, "kWh/h²")

# Promedios por hora (hora n = NSM entre n·3600 y (n+1)·3600 − 900; 1460 obs. por hora)
prom = df.groupby(df["NSM"]//3600)["Usage_kWh"].mean()
print(prom.round(2).to_string())

# Gráfico
xs = np.linspace(0, 85500, 500)
plt.figure(figsize=(9, 5))
plt.scatter(x/3600, y, s=2, color="lightgray", alpha=0.35, label="Las 35 040 observaciones (15 min)")
plt.scatter(prom.index + 0.5, prom.values, color="black", zorder=3, label="Promedio anual por hora (posición n:30)")
plt.plot(xs/3600, b[0]+b[1]*xs+b[2]*xs**2, color="tab:red", lw=2, label="Parábola ajustada con las 35 040 filas")
plt.axhline(0, color="gray", lw=0.8, ls="--")
plt.xlabel("Hora del día"); plt.ylabel("kWh por intervalo de 15 min")
plt.xticks(range(0, 25, 3)); plt.legend(loc="upper left", fontsize=8); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figA1.png", dpi=200)