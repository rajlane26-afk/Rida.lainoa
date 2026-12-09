
# EMAITZA ONENA: Exekutatu ondoren bete
# MAE: Pendiente
# R^2: Pendiente

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score


# CSV fitxategia irakurri
df = pd.read_csv('./data/players_22.csv', low_memory=False)


# Ezaugarriak prestatu
ezaugarriak = [
    'age',
    'overall',
    'potential',
    'international_reputation',
    'pace',
    'shooting',
    'passing',
    'dribbling',
    'defending',
    'physic',
    'attacking_crossing',
    'attacking_finishing',
    'attacking_heading_accuracy',
    'attacking_short_passing',
    'attacking_volleys',
    'skill_dribbling',
    'skill_curve',
    'skill_fk_accuracy',
    'skill_long_passing',
    'skill_ball_control',
    'movement_acceleration',
    'movement_sprint_speed',
    'movement_agility',
    'movement_reactions',
    'movement_balance',
    'power_shot_power',
    'power_jumping',
    'power_stamina',
    'power_strength',
    'power_long_shots',
    'mentality_aggression',
    'mentality_interceptions',
    'mentality_positioning',
    'mentality_vision',
    'mentality_penalties',
    'mentality_composure',
    'defending_marking_awareness',
    'defending_standing_tackle',
    'defending_sliding_tackle',
    'goalkeeping_diving',
    'goalkeeping_handling',
    'goalkeeping_kicking',
    'goalkeeping_positioning'
]


######################################################
##### HEMEN ezaugarriak eta algoritmoa ALDATU #####

algoritmoa = 'RandomForest'

######################################################
######################################################


# Iragarri beharreko balioa
asmatu_beharrekoa = 'value_eur'


# Erabili beharreko zutabeak prestatu
df = df[ezaugarriak + [asmatu_beharrekoa]].copy()


# Balio ez-numerikoak zenbakietara bihurtu
for zutabea in ezaugarriak + [asmatu_beharrekoa]:
    df[zutabea] = pd.to_numeric(df[zutabea], errors='coerce')


# Helburuko balioa falta duten jokalariak kendu
df = df.dropna(subset=[asmatu_beharrekoa])


# X eta y prestatu
X = df[ezaugarriak]
y = df[asmatu_beharrekoa]


# Datuak banatu (EZ ALDATU)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Ezaugarri hutsei balioa eman
imputer = SimpleImputer(strategy='median')

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)


# Algoritmoa aukeratu
if algoritmoa == 'LinearRegression':

    model = LinearRegression()

elif algoritmoa == 'GradientBoosting':

    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=3,
        subsample=0.8,
        random_state=42
    )

elif algoritmoa == 'RandomForest':

    model = RandomForestRegressor(
        n_estimators=300,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

else:
    raise ValueError('Algoritmoa ez da zuzena')


# Eredua entrenatu
model.fit(X_train, y_train)


# Iragarpenak egin
preds = model.predict(X_test)


# Emaitzak ebaluatu
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)


# Emaitzak erakutsi
print('\n========== EMAITZAK ==========')
print('Algoritmoa:', algoritmoa)
print(f'MAE: {mae:.2f} EUR')
print(f'R^2: {r2:.4f}')
