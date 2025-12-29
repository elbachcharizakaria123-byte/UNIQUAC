import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson

def uniquac_binary(x1, T, r1, r2, q1, q2, a12, a21):
    '''uniquac se differe de NRTL par prendre en consideration la geometrie de la molecule
     et on a une nouvelle relation de calcul de  (  ln gamma-i = ln gamma-i combinatorielle(effets de taille et forme des molécules) + ln gamma-i résiduelle(interactions énergétiques)  )'''
    
    """
    Calcul des coefficients d’activite avec UNIQUAC binaire deux composantes 
    
    Parametres :
    -----------
    x1 : float ou array -> Fraction molaire du constituant 1
    T : float -> Temperature (K)
    r1, r2 : float -> Parametres de volume
    q1, q2 : float -> Parametres de surface
    a12, a21 : float -> Parametres d’energie (K)
    
    Retourne :
    ---------
    gamma1, gamma2 : float ou array -> Coefficients d’activite
    """
    z = 10  # Nombre de coordination 
    ''' nombre de molécules voisines entourant une molécule centrale'''
    x2 = 1 - x1 
    '''fraction molaire puisque X1+X2=1'''

    # Fractions de volume
    '''basée sur la taille r '''
    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)

    # Fractions de surface
    '''basée sur l'aire superficielle q '''
    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)

    '''les deux parametres sont calculés à partir de volume et surface de van der walls -- ri=Vi/15.17 et qi=Ai/2.5*10^9
    ses parametres sont calcules et organiser dans un tableau pour plusieurs molecule'''
    # Parametres l
    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    '''ce parametre Li sert à corriger l'entropie de mélange en tenant compte de la forme géométrique réelle des molécules 
    en utilisant les parametre ri et qi'''

    # Partie combinatorielle
    ln_gamma1_comb = np.log(phi1 / x1) + (z / 2) * q1 * np.log(theta1 / phi1) + \
                     l1 - (phi1 / x1) * (x1 * l1 + x2 * l2)
    ln_gamma2_comb = np.log(phi2 / x2) + (z / 2) * q2 * np.log(theta2 / phi2) + \
                     l2 - (phi2 / x2) * (x1 * l1 + x2 * l2)
    '''les deux expressions = pour calculer ln i combinatoire(effet de taille et forme) '''
    # Parametres tau
    '''pour l'utiliser dans le calcul de ln gamma-i residuelle'''
    tau12 = np.exp(-a12 / T)
    tau21 = np.exp(-a21 / T)

    # Partie residuelle
    '''formule de calcul des ln gamma residuelle'''
    ln_gamma1_res = q1 * (1 - np.log(theta1 + theta2 * tau21) - \
                     theta1 / (theta1 + theta2 * tau21) - \
                     theta2 * tau12 / (theta2 + theta1 * tau12))
    ln_gamma2_res = q2 * (1 - np.log(theta2 + theta1 * tau12) - \
                     theta2 / (theta2 + theta1 * tau12) - \
                     theta1 * tau21 / (theta1 + theta2 * tau21))

    # Total
    ln_gamma1 = ln_gamma1_comb + ln_gamma1_res
    ln_gamma2 = ln_gamma2_comb + ln_gamma2_res

    gamma1 = np.exp(ln_gamma1)
    gamma2 = np.exp(ln_gamma2)

    return gamma1, gamma2

# --- Exemple : Acetone (1) - Chloroforme (2) a 50 C ---
'''on va passer maintenant pour etuider un cas exemple d'un melange entre Aceton et chloroforme'''
T = 323.15  # K

# Parametres structurels
'''parametre de volume et surface d'acetone'''
r1, q1 = 2.574, 2.336  # Acetone
'''parametre de volume et surface de chloroforme'''
r2, q2 = 2.870, 2.410  # Chloroforme

# Parametres d’energie (K)
a12 = -52.39
a21 = 340.35

# --- Calcul ---
x1_range = np.linspace(0.001, 0.999, 100)
'''cette ligne a role de prendre 100 differente fraction molaire d'acetone de 0.001 jusau'à 0.999'''
gamma1_vals, gamma2_vals = uniquac_binary(x1_range, T, r1, r2, q1, q2, a12, a21)
'''on a declaré fonction pour  calculer les 100 valeurs de gammai en un seul coup'''
# --- Affichage ---
print("Resultats UNIQUAC pour Acetone (1) - Chloroforme (2) a T = 50 C")
print("=" * 60)
print(f"{'x_acetone':<12} {'gamma_acetone':<15} {'gamma_chloro':<15}")
print("-" * 60)
'''cette partie juste pour afficher les resultats d'une manière claire et organiser'''

for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<15.4f} {gamma2_vals[i]:<15.4f}")
    '''cette boucle est pour afficher 5 points de fraction d'acetone '''

# --- Verification de Gibbs-Duhem ---
area1 = simpson(y=np.log(gamma1_vals), x=x1_range)
area2 = simpson(y=np.log(gamma2_vals), x=(1 - x1_range))
'''intégration numérique  DE Ln gamma-i pour vérifier la cohérence thermodynamique 
Selon la loi de Gibbs-Duhem, l'aire totale sous les courbes d'activité combinées doit être proche de zéro.
 C'est un test de pour s'assurer que le modèle ne viole pas les lois de la physique.
'''
print(f"\nVerification Gibbs-Duhem :")
print(f"Aire ln(gamma1): {area1:.6f}")
print(f"Aire ln(gamma2): {area2:.6f}")
print(f"Difference : {abs(area1 + area2):.6f} (devrait etre proche de 0)")
'''Si le modèle UNIQUAC est correctement implémenté et que les paramètres sont cohérents, 
la somme doit être quasiment égale à 0.'''

# --- Graphique ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5)) 
'''partie sert à representrer deux graphes ax1(Coefficients d’activite) et ax2(Energie de Gibbs excedentaire)  dans une seule page allonger 14 pouce de large et 5 de haut'''
# Graphique 1 : Coefficients d’activite
ax1.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='gamma (acetone)')
ax1.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='gamma (chloroforme)')
''' axe X represente la fraction molaire et axe Y presente gamma1 et 2  avec b et r les couleurs(bleu et rouge)
 de chaque courbe correspond à l'acetone et chloroforme titré par label'''
ax1.axhline(y=1, color='k', linestyle='--', alpha=0.3)
'''tracage d'une ligne horizontale à gamma=1 d'une maniere discontinus --- . tous ce qui est au dessus de cette ligne montre une 
déviation positive gamma>1 (répulsion entre molécules) '''
ax1.set_xlabel('Fraction molaire acetone, x1', fontsize=11)
ax1.set_ylabel('Coefficient d\'activite', fontsize=11)
'''nommination des axes X Y'''
ax1.set_title('UNIQUAC : Coefficients d\'activite', fontweight='bold')
'''titre de graphe en gras'''
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# Graphique 2 : Energie de Gibbs excedentaire
GE_RT = x1_range * np.log(gamma1_vals) + (1 - x1_range) * np.log(gamma2_vals)
'''calcule l'énergie  par rapport à un mélange parfait'''
ax2.plot(x1_range, GE_RT, 'g-', linewidth=2)
'''tracage de courbe en vert g=green '''
ax2.set_xlabel('Fraction molaire acetone, x1', fontsize=11)
ax2.set_ylabel('$G^E / RT$', fontsize=11)
'''nommer les axes X=Fraction molaire acetone et Y=$G^E / RT$'''
ax2.set_title('Energie de Gibbs excedentaire', fontweight='bold')
'''titre de graphe en haut et en gras'''
ax2.grid(True, alpha=0.3)
'''pour Afficher le petit encadré qui dit "bleu = acetone, rouge = chloroforme'''
ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
'''pour le quadrillage en arriere plan de courbe pour faciliter la lecture des valeurs'''

plt.tight_layout()
plt.savefig('uniquac_acetone_chloroforme.png', dpi=300, bbox_inches='tight')
plt.show()
