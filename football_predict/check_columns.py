import pandas as pd
import joblib

# 加载数据
match_df = pd.read_csv('results.csv')
elo_dict = joblib.load('latest_elo.pkl')

# 查看前几支球队
print("Elo 字典中的球队示例（前20）:")
print(list(elo_dict.keys())[:20])

print("\n比赛数据中的主队示例（前20）:")
print(match_df['home_team'].dropna().unique()[:20])

print("\n比赛数据中的客队示例（前20）:")
print(match_df['away_team'].dropna().unique()[:20])

# 检查匹配情况
match_df['home_elo'] = match_df['home_team'].map(elo_dict)
match_df['away_elo'] = match_df['away_team'].map(elo_dict)

matched_home = match_df['home_elo'].notna().sum()
matched_away = match_df['away_elo'].notna().sum()
print(f"\n成功匹配到 home_elo 的行数: {matched_home} / {len(match_df)}")
print(f"成功匹配到 away_elo 的行数: {matched_away} / {len(match_df)}")

# 显示一些匹配失败的例子
unmatched_home = match_df[match_df['home_elo'].isna()]['home_team'].unique()
print(f"\n无法匹配的主队示例（前10）: {list(unmatched_home)[:10]}")