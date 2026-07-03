import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 读取数据（确保文件名正确）
df = pd.read_csv('results.csv')
print(f"数据行数: {len(df)}")

# 预处理
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year

def get_result(row):
    if row['home_score'] > row['away_score']:
        return 'H'
    elif row['home_score'] < row['away_score']:
        return 'A'
    else:
        return 'D'
df['target'] = df.apply(get_result, axis=1)
print("目标分布:\n", df['target'].value_counts())

# 特征：是否友谊赛
df['is_friendly'] = df['tournament'].str.contains('Friendly', case=False, na=False).astype(int)

# 计算 Elo
def calculate_elo(df, initial_elo=1500, K=32):
    df_sorted = df.sort_values('date').copy()
    elo = {}
    home_elos, away_elos = [], []
    for idx, row in df_sorted.iterrows():
        home, away = row['home_team'], row['away_team']
        if home not in elo:
            elo[home] = initial_elo
        if away not in elo:
            elo[away] = initial_elo
        r_home, r_away = elo[home], elo[away]
        home_elos.append(r_home)
        away_elos.append(r_away)

        expected_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
        result = row['target']
        if result == 'H':
            s_h, s_a = 1, 0
        elif result == 'A':
            s_h, s_a = 0, 1
        else:
            s_h, s_a = 0.5, 0.5

        elo[home] = r_home + K * (s_h - expected_home)
        elo[away] = r_away + K * (s_a - (1 - expected_home))

    df_sorted['home_elo'] = home_elos
    df_sorted['away_elo'] = away_elos
    return df_sorted

print("计算 Elo 中...")
df_elo = calculate_elo(df)
df_elo['elo_diff'] = df_elo['home_elo'] - df_elo['away_elo']

# 特征和标签
features = ['home_elo', 'away_elo', 'elo_diff', 'is_friendly']
X = df_elo[features]
le = LabelEncoder()
y = le.fit_transform(df_elo['target'])

# 按年份划分（2018年以前训练，之后测试）
train_mask = df_elo['year'] < 2018
X_train, X_test = X[train_mask], X[~train_mask]
y_train, y_test = y[train_mask], y[~train_mask]
print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")

# 训练
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 评估
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"准确率: {acc:.4f}")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# 保存模型
joblib.dump(model, 'football_model.pkl')
joblib.dump(le, 'label_encoder.pkl')

# 保存最新 Elo
latest_elo = {}
for _, row in df_elo.sort_values('date').iterrows():
    latest_elo[row['home_team']] = row['home_elo']
    latest_elo[row['away_team']] = row['away_elo']
joblib.dump(latest_elo, 'latest_elo.pkl')
team_names = sorted(latest_elo.keys())
joblib.dump(team_names, 'team_names.pkl')

print(f"完成！共 {len(team_names)} 支球队。")
print("示例球队:", team_names[:20])