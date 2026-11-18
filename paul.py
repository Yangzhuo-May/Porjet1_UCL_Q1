import numpy as np
from matplotlib import pyplot as plt

#---------définir variables------------
m = 2.0    # kg
g = 9.81   # m/s**2

fd = float(input("entrez un coefficient de frottement : "))
d = 15.0   # m  distance horizontale entre les ancrages
h = 2.75   # m  dénivelé entre les ancrages
h1 = float(input("entrez la hauteur du plus haut point d'ancrage : "))
h2 = h1 - h   # hauteur de l'ancrage bas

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
u[0] = 7.57   # départ près de l'ancrage haut (x = 0)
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
v = -b * np.sqrt(1 - u**2 / a**2)   # exo 3 annexe H2, première ligne

# passage aux coordonnées réelles (x horizontal depuis l'ancrage haut, y = altitude)
x = d / 2 - (u * np.cos(alpha) - v * np.sin(alpha))
y = h1 - h / 2 + u * np.sin(alpha) + v * np.cos(alpha)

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
plt.figure(figsize=(10, 9))

# trajectoire réelle de la cabine
plt.subplot(3, 1, 1)
plt.plot(x, y, color="b", label="Trajectoire")
plt.plot([0, d], [h1, h2], "ko", label="Ancrages")
plt.title("Simulation du système de câble")
plt.xlabel("Distance horizontale x (m)")
plt.ylabel("Altitude y (m)")
plt.legend()

# position u au cours du temps
plt.subplot(3, 1, 2)
plt.plot(t, u, color="b", label="Position u(t)")
plt.plot(t, v, color="r", label="Position v(t)")
plt.axhline(u_eq, color="gray", linestyle="--", label="Équilibre")
plt.xlabel("Temps (s)")
plt.ylabel("u (m)")
plt.legend()

# vitesse au cours du temps
plt.subplot(3, 1, 3)
plt.plot(t, du, color="r", label="Vitesse u'(t)")
plt.xlabel("Temps (s)")
plt.ylabel("u' (m/s)")
plt.legend()
plt.tight_layout()
plt.show()