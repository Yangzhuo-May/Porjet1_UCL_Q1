import numpy as np
from matplotlib import pyplot as plt

#---------définir variables------------
m = 2.0    # kg
g = 9.81   # m/s**2

fd = float(input("entrez un coefficient de frottement : "))
d = 15.0   # m  distance horizontale entre les ancrages
h = 2.75   # m  dénivelé entre les ancrages
h_diff = 2.75 #m
h1 = float(input("entrez la hauteur du plus haut point d'ancrage : "))
h2 = h1 - h_diff   # hauteur de l'ancrage bas

h = h2 - h1
L = 15.5   # m  longueur du câble
f = np.sqrt(d**2 + h**2)    # distance entre les ancrages
alpha = np.arctan(h / d)    # inclinaison de la droite entre les ancrages
a = L / 2                       # demi grand axe
b = np.sqrt((L**2 - f**2) / 4)  # demi petit axe
c = f / 2                       # les ancrages (foyers) sont en u = +c (haut) et u = -c (bas)

#-----tableau temps-----
end = 20
step = 0.01
t = np.arange(0, end, step)

#--------listes de résultats vides-------------
u = np.zeros_like(t)
du = np.zeros_like(t)
ddu = np.zeros_like(t)

#----------conditions initiales--------------
# u positif = côté de l'ancrage HAUT (l'altitude augmente avec u)
u[0] = -c   # départ près de l'ancrage haut (x = 0)
du[0] = 0

#------------fonctions------------
def acceleration(u_i, du_i):
   """Accélération ü (exo 6 annexe H2, dernière ligne)."""
   s = np.sqrt(1 - u_i**2 / a**2)
   v_prime = (b * u_i) / (a**2 * s)
   v_second = b / (a**2 * s**3)
   return (
       -(v_prime * v_second * du_i**2) / (1 + v_prime**2)
       - (fd * du_i / m)
       - g * (np.sin(alpha) + v_prime * np.cos(alpha)) / (1 + v_prime**2)
   )

#------------calculs------------
n = len(t)   # nombre de points réellement calculés
arrivee = False
for i in range(len(t) - 1):
   ddu[i] = acceleration(u[i], du[i])

   # Euler semi-implicite : on utilise la nouvelle vitesse pour la position
   du[i+1] = du[i] + ddu[i] * step
   u[i+1] = u[i] + du[i+1] * step

   # arrêt si le mobile atteint l'ancrage bas
   if u[i+1] <= -c:
       u[i+1] = -c
       n = i + 2
       arrivee = True
       break

ddu[n-1] = acceleration(u[n-1], du[n-1]) if abs(u[n-1]) < a else ddu[n-2]

# on ne garde que la partie calculée
t, u, du, ddu = t[:n], u[:n], du[:n], ddu[:n]
v = -b * np.sqrt(np.maximum(1.0 - u**2 / a**2, 0.0))   # exo 3 annexe H2, première ligne

val = np.maximum(1.0 - u**2 / a**2, 1e-6)
s_val = np.sqrt(val)
v_prime = (b * u) / (a**2 * s_val)
v_second = b / (a**2 * s_val**3)

dv = v_prime * du
ddv = v_second * (du**2) + v_prime * ddu

# passage aux coordonnées réelles (x horizontal depuis l'ancrage haut, y = altitude)
x = d / 2 + u * np.cos(alpha) - v * np.sin(alpha)
y = h1 + h / 2 + u * np.sin(alpha) + v * np.cos(alpha)

dx = du * np.cos(alpha) + dv * np.sin(alpha)
dy = du * np.sin(alpha) + dv * np.cos(alpha)

ddx = ddu * np.cos(alpha) + ddv * np.sin(alpha)
ddy = ddu * np.sin(alpha) + ddv * np.cos(alpha)

v_norm = np.hypot(dx, dy)
a_norm = np.hypot(ddx, ddy)

E_pot = m*g*y 
E_cin = 0.5 * m*((1.0 + v_prime**2)*du)**2
E_tot = E_pot + E_cin

#----------résultats texte--------------
k = -np.tan(alpha) * a**2 / b
u_eq = -np.sqrt(k**2 / (1 + k**2 / a**2))
print(f"Position d'équilibre : u = {u_eq:.2f} m")
if arrivee:
   print(f"Arrivée à l'ancrage bas après {t[-1]:.2f} s, vitesse = {abs(du[-1]):.2f} m/s")
else:
   print(f"Le mobile n'atteint pas l'ancrage bas en {end} s "
         f"(position finale u = {u[-1]:.2f} m)")

#----------graphiques--------------
# plt.figure(figsize=(10, 12))
plt.figure(figsize=(11, 12))

# position u au cours du temps
plt.subplot(4, 1, 1)
plt.plot(u, v, label="Trajectoire ellipse", color="b")
plt.title("Simulation du système de câble")
plt.xlabel("Position u (m)")
plt.ylabel("Altitude v (m)")
plt.legend()

# vitesse au cours du temps
plt.subplot(4, 1, 2)
plt.plot(t, u, color="b", label="Position u(t)")
plt.plot(t, v, color="r", label="Position v(t)")
plt.axhline(u_eq, color="gray", linestyle="--", label="Équilibre u")
plt.xlabel("Temps (s)")
plt.ylabel("Positions (m)")
plt.grid(True)
plt.legend()

# vitesse au cours du temps
plt.subplot(4, 1, 3)
plt.plot(t, du, color="b", label="Vitesse u'(t)")
plt.plot(t, dv, color="r", label="Vitesse v'(t)")
plt.xlabel("Temps (s)")
plt.ylabel("Vitesses (m/s)")
plt.grid(True)
plt.legend()

# accélération
plt.subplot(4, 1, 4)
plt.plot(t, ddu, color="b", label="Accélération u''(t)")
plt.plot(t, ddv, color="r", label="Accélération v''(t)")
plt.xlabel("Temps (s)")
plt.ylabel("Accélérations (m/s²)")
plt.grid(True)
plt.legend()

plt.tight_layout()

# ----------graphiques 2 : Système (x, y)--------------
plt.figure(figsize=(11, 15))

# trajectoire
plt.subplot(4, 1, 1)
plt.plot(x, y, color="b", label="Trajectoire")
plt.plot([0, d], [h1, h2], "ko", label="Ancrages")
plt.title("Simulation du système de câble & Cinématique de v")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.grid(True)
plt.legend()

# trajectoire réelle de la cabine
plt.subplot(4, 1, 2)
plt.plot(t, x, color="b", label="x(t)")
plt.plot(t, y, color="r", label="y(t)")
plt.xlabel("Temps (s)")
plt.ylabel("Coordonnées x, y (m)")
plt.grid(True)
plt.legend()

# vitesses dx(t), dy(t) dans le repère (x, y)
plt.subplot(4, 1, 3)
plt.plot(t, dx, color="b", label="Vitesse x'(t)")
plt.plot(t, dy, color="r", label="Vitesse y'(t)")
plt.plot(t, v_norm, color="g", linestyle="--", label="|v|(t)")
plt.xlabel("Temps (s)")
plt.ylabel("Vitesses x', y' (m/s)")
plt.grid(True)
plt.legend()

# accélérations ddx(t), ddy(t) dans le repère (x, y)
plt.subplot(4, 1, 4)
plt.plot(t, ddx, color="b", label="Accélération x''(t)")
plt.plot(t, ddy, color="r", label="Accélération y''(t)")
plt.plot(t, a_norm, color="g", linestyle="--", label="|a|(t)")
plt.xlabel("Temps (s)")
plt.ylabel("Accélérations x'', y'' (m/s²)")
plt.grid(True)
plt.legend()

# énergie
plt.figure(figsize=(11, 10))

plt.plot(t, E_pot, label="E_pot") 
plt.plot(t, E_cin, label="E_cin") 
plt.plot(t, E_tot, label="E_tot") 
plt.xlabel("t [s]") 
plt.ylabel("E [J]") 
plt.legend() 
plt.grid(True)

plt.figure(figsize=(11, 10))

plt.plot(u, du, label="u")
plt.plot(v, dv, label = "v")
plt.legend() 
plt.grid(True)

plt.tight_layout()
plt.show()