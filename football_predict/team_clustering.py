import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib

# 加载数据
df = pd.read_csv('results.csv')
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year

# 只使用近10年数据（避免远古球队风格差异）
df_recent = df[df['year'] >= 2015].copy()

# 收集所有球队
teams = set(df_recent['home_team']).union(set(df_recent['away_team']))
team_features = []

for team in teams:
    # 该球队作为主队的比赛
    home_matches = df_recent[df_recent['home_team'] == team].copy()
    # 作为客队的比赛
    away_matches = df_recent[df_recent['away_team'] == team].copy()
    
    # 计算主队场均进球/失球
    home_goals_scored = home_matches['home_score'].mean() if len(home_matches) > 0 else 0
    home_goals_conceded = home_matches['away_score'].mean() if len(home_matches) > 0 else 0
    # 客队视角场均进球/失球
    away_goals_scored = away_matches['away_score'].mean() if len(away_matches) > 0 else 0
    away_goals_conceded = away_matches['home_score'].mean() if len(away_matches) > 0 else 0
    
    # 总场均进球（主+客）
    avg_goals_scored = (home_goals_scored * len(home_matches) + away_goals_scored * len(away_matches)) / (len(home_matches) + len(away_matches)) if (len(home_matches)+len(away_matches))>0 else 0
    avg_goals_conceded = (home_goals_conceded * len(home_matches) + away_goals_conceded * len(away_matches)) / (len(home_matches) + len(away_matches)) if (len(home_matches)+len(away_matches))>0 else 0
    avg_goal_diff = avg_goals_scored - avg_goals_conceded
    
    # 友谊赛比例（该球队参与的所有比赛中友谊赛占比）
    all_matches = pd.concat([home_matches, away_matches])
    friendly_ratio = all_matches['tournament'].str.contains('Friendly', case=False, na=False).mean() if len(all_matches)>0 else 0
    
    # 平均 Elo（从已有的 latest_elo 或临时计算）
    # 为了简单，这里用训练脚本中的 Elo 值，如果没有就跳过
    try:
        elo_dict = joblib.load('latest_elo.pkl')
        elo_val = elo_dict.get(team, 1500)
    except:
        elo_val = 1500
    
    team_features.append({
        'team': team,
        'avg_goals_scored': avg_goals_scored,
        'avg_goals_conceded': avg_goals_conceded,
        'avg_goal_diff': avg_goal_diff,
        'friendly_ratio': friendly_ratio,
        'elo': elo_val
    })

team_df = pd.DataFrame(team_features)
print(f"共 {len(team_df)} 支球队")

# 选取特征列（去掉球队名）
X = team_df[['avg_goals_scored', 'avg_goals_conceded', 'avg_goal_diff', 'friendly_ratio', 'elo']]

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 聚类（选择4类，你可以用肘部法则验证）
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
team_df['cluster'] = kmeans.fit_predict(X_scaled)

# 保存聚类模型和相关数据
joblib.dump(kmeans, 'kmeans_model.pkl')
joblib.dump(scaler, 'cluster_scaler.pkl')
joblib.dump(team_df, 'team_clusters.pkl')

# 打印每个簇的特点
print("\n聚类结果示例（每簇前5队）：")
for c in range(4):
    print(f"\n簇 {c}:")
    print(team_df[team_df['cluster']==c][['team', 'avg_goals_scored', 'avg_goals_conceded', 'friendly_ratio']].head(5))