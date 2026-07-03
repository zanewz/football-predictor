import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import GridSearchCV
import joblib

# ===== 1. 数据读取与基础预处理 =====
df = pd.read_csv('results.csv')
print(f"原始数据量: {len(df)}")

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

df['is_friendly'] = df['tournament'].str.contains('Friendly', case=False, na=False).astype(int)

if 'neutral' in df.columns:
    df['neutral'] = df['neutral'].astype(str).str.upper().str.contains('TRUE').astype(int)
else:
    neutral_keywords = ['World Cup', 'Euro', 'Copa America', 'Africa Cup', 'Asian Cup',
                        'Gold Cup', 'Confederations Cup', 'Olympics', 'Finalissima']
    def infer_neutral(tournament):
        if pd.isna(tournament):
            return 0
        t = str(tournament)
        for kw in neutral_keywords:
            if kw.lower() in t.lower():
                return 1
        return 0
    df['neutral'] = df['tournament'].apply(infer_neutral)

# ===== 2. 动态 Elo 积分递推计算 =====
df_elo_input = df[df['year'] >= 2000].copy()
print(f"参与 Elo 递推计算的数据量（2000年起）: {len(df_elo_input)}")

def calculate_elo(df_data, initial_elo=1500, K_base=32, HCA=100):
    df_sorted = df_data.sort_values('date').copy()
    elo = {}
    home_elos, away_elos = [], []
    
    for idx, row in df_sorted.iterrows():
        home, away = row['home_team'], row['away_team']
        if home not in elo: elo[home] = initial_elo
        if away not in elo: elo[away] = initial_elo
        
        r_home, r_away = elo[home], elo[away]
        home_elos.append(r_home)
        away_elos.append(r_away)
        
        current_hca = 0 if row['neutral'] == 1 else HCA
        expected_home = 1 / (1 + 10 ** ((r_away - (r_home + current_hca)) / 400))
        
        result = row['target']
        s_h = 1.0 if result == 'H' else 0.5 if result == 'D' else 0.0
        s_a = 1.0 if result == 'A' else 0.5 if result == 'D' else 0.0
        
        goal_diff = abs(row['home_score'] - row['away_score'])
        if goal_diff <= 1:
            G = 1.0
        elif goal_diff == 2:
            G = 1.5
        else:
            G = (11 + goal_diff) / 8.0
            
        K_dyn = K_base * G
        
        elo[home] = r_home + K_dyn * (s_h - expected_home)
        elo[away] = r_away + K_dyn * (s_a - (1 - expected_home))
        
    df_sorted['home_elo'] = home_elos
    df_sorted['away_elo'] = away_elos
    return df_sorted

print("计算 Elo 递推积分中...")
df_elo = calculate_elo(df_elo_input)
df_elo['elo_diff'] = df_elo['home_elo'] - df_elo['away_elo']
df_elo['home_advantage'] = (1 - df_elo['neutral']) * 100

# ===== 3. 核心新增：滚动窗口特征（近期状态 + 对手强度） =====
print("计算近期状态与对手强度特征中...")

# 筛选出用于训练的数据（2018年起）
df_model = df_elo[df_elo['year'] >= 2018].copy().reset_index(drop=True)

team_history = {}  # 存储每支球队的历史记录: {team: [{'score': float, 'opp_elo': float}]}
home_form_list = []
away_form_list = []
home_opp_elo_list = []
away_opp_elo_list = []

for idx, row in df_model.iterrows():
    home = row['home_team']
    away = row['away_team']
    
    # 初始化历史记录
    if home not in team_history:
        team_history[home] = []
    if away not in team_history:
        team_history[away] = []
    
    # --- 获取历史记录（仅当前比赛之前）---
    h_records = team_history[home]
    a_records = team_history[away]
    
    # --- 特征1：近期状态（近5场胜率）---
    h_recent_scores = [r['score'] for r in h_records[-5:]] if h_records else []
    a_recent_scores = [r['score'] for r in a_records[-5:]] if a_records else []
    
    home_form = sum(h_recent_scores) / len(h_recent_scores) if h_recent_scores else 0.5
    away_form = sum(a_recent_scores) / len(a_recent_scores) if a_recent_scores else 0.5
    
    home_form_list.append(home_form)
    away_form_list.append(away_form)
    
    # --- 特征2：对手强度（近5场对手平均Elo）---
    h_opp_elos = [r['opp_elo'] for r in h_records[-5:]] if h_records else []
    a_opp_elos = [r['opp_elo'] for r in a_records[-5:]] if a_records else []
    
    home_opp_elo = sum(h_opp_elos) / len(h_opp_elos) if h_opp_elos else 1500
    away_opp_elo = sum(a_opp_elos) / len(a_opp_elos) if a_opp_elos else 1500
    
    home_opp_elo_list.append(home_opp_elo)
    away_opp_elo_list.append(away_opp_elo)
    
    # --- 记录本场比赛数据，供后续比赛使用 ---
    result = row['target']
    h_score = 1.0 if result == 'H' else 0.5 if result == 'D' else 0.0
    a_score = 1.0 if result == 'A' else 0.5 if result == 'D' else 0.0
    
    # 注意：这里记录的是本场比赛的Elo，用于计算后续比赛的“对手强度”
    team_history[home].append({'score': h_score, 'opp_elo': row['away_elo']})
    team_history[away].append({'score': a_score, 'opp_elo': row['home_elo']})

# 将新特征添加到 df_model
df_model['home_form'] = home_form_list
df_model['away_form'] = away_form_list
df_model['home_opp_elo'] = home_opp_elo_list
df_model['away_opp_elo'] = away_opp_elo_list

print(f"新特征已添加，数据集共 {len(df_model)} 行")

# ===== 4. 机器学习模型构建与训练 =====
# 原特征 + 新特征
features = [
    'home_elo', 'away_elo', 'elo_diff', 'is_friendly', 'neutral', 'home_advantage',
    'home_form', 'away_form', 'home_opp_elo', 'away_opp_elo'
]
X = df_model[features]
le = LabelEncoder()
y = le.fit_transform(df_model['target'])

# 时间衰减权重
reference_date = df_model['date'].max()
days_ago = (reference_date - df_model['date']).dt.days
weights = np.exp(-days_ago / 365)
weights = np.minimum(weights, 1.0)

# 时序切割数据集
train_size = int(len(df_model) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]
weights_train = weights[:train_size]
print(f"训练集: {len(X_train)} 场, 测试集: {len(X_test)} 场")

# 双重权重：时间衰减 × 类别平衡
class_weights = compute_sample_weight(class_weight='balanced', y=y_train)
combined_weights = weights_train * class_weights

# XGBoost 模型（网格搜索）
xgb_model = xgb.XGBClassifier(
    objective='multi:softprob',
    num_class=3,
    device='cpu',       # 改成 cpu，避免 GPU 兼容问题
    random_state=42
)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 4, 5],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

print("\n🚀 启动超参数网格搜索（可能需要几分钟）...")
grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    scoring='f1_macro',
    cv=3,
    verbose=1
)

grid_search.fit(X_train, y_train, sample_weight=combined_weights)
print(f"\n✅ 最佳参数: {grid_search.best_params_}")

# ===== 5. 模型评估 =====
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 模型准确率: {acc:.4f}")
print("\n分类报告:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# 特征重要性（看看谁最有用）
importance = best_model.feature_importances_
for name, imp in zip(features, importance):
    print(f"  {name}: {imp:.4f}")

# ===== 6. 保存模型 =====
joblib.dump(best_model, 'football_model.pkl')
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