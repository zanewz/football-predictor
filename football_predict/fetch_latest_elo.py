import pandas as pd
from soccerdata import ClubElo
import joblib

print("正在从 Club Elo 获取最新球队评分...")
cl = ClubElo()
elo_df = cl.read_by_date()
print(f"成功获取 {len(elo_df)} 支球队的数据")

# 数据框的索引是球队名，列 'elo' 是评分
elo_dict = elo_df['elo'].to_dict()
joblib.dump(elo_dict, 'latest_elo.pkl')

team_list = sorted(elo_dict.keys())
joblib.dump(team_list, 'team_names.pkl')
print(f"完成！共 {len(team_list)} 支球队。示例：{team_list[:10]}")