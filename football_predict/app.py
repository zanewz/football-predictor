import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import json
import os
import xgboost as xgb

st.set_page_config(page_title="国际足球比赛预测", layout="centered")

# ---------- 球队阵容加载 ----------
@st.cache_data
def load_squad(team_name):
    try:
        squad_file = os.path.join('data', 'squads', f'{team_name}.json')
        if not os.path.exists(squad_file):
            return None
        with open(squad_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        st.error(f"加载 {team_name} 阵容时出错: {e}")
        return None

# ---------- 加载预测模型 ----------
@st.cache_resource
def load_all():
    model = joblib.load('football_model.pkl')
    # 强制切换到 CPU，避免 GPU 兼容问题
    model.set_params(device='cpu')
    le = joblib.load('label_encoder.pkl')
    elo_dict = joblib.load('latest_elo.pkl')
    team_list = sorted(elo_dict.keys())
    return model, le, elo_dict, team_list

model, le, elo_dict, team_list = load_all()

# ---------- 加载聚类模型 ----------
@st.cache_resource
def load_clustering():
    try:
        kmeans = joblib.load('kmeans_model.pkl')
        scaler = joblib.load('cluster_scaler.pkl')
        team_clusters = joblib.load('team_clusters.pkl')
        return kmeans, scaler, team_clusters
    except Exception as e:
        st.error(f"加载聚类模型失败: {e}")
        return None, None, None

kmeans, scaler, team_clusters = load_clustering()

# ---------- 辅助函数：实时计算近期状态 & 对手强度 ----------
def get_live_features(team, elo_dict):
    """
    从 results.csv 中提取某球队最近 5 场比赛的：
    - 胜率（form）
    - 对手平均 Elo（opp_elo_avg）
    """
    df_temp = pd.read_csv('results.csv')
    df_temp['date'] = pd.to_datetime(df_temp['date'])
    df_temp = df_temp.sort_values('date').reset_index(drop=True)

    mask = (df_temp['home_team'] == team) | (df_temp['away_team'] == team)
    team_matches = df_temp[mask].copy()

    if len(team_matches) == 0:
        return 0.5, 1500

    recent = team_matches.tail(5)  # 最近 5 场
    scores = []
    opp_elos = []

    for _, row in recent.iterrows():
        if row['home_team'] == team:
            # 主队视角
            result = 'H' if row['home_score'] > row['away_score'] else 'D' if row['home_score'] == row['away_score'] else 'A'
            score = 1.0 if result == 'H' else 0.5 if result == 'D' else 0.0
            opp = row['away_team']
        else:
            # 客队视角
            result = 'A' if row['away_score'] > row['home_score'] else 'D' if row['away_score'] == row['home_score'] else 'H'
            score = 1.0 if result == 'A' else 0.5 if result == 'D' else 0.0
            opp = row['home_team']

        scores.append(score)
        opp_elo = elo_dict.get(opp, 1500)   # 从最新 Elo 字典获取对手当前强度
        opp_elos.append(opp_elo)

    form = sum(scores) / len(scores) if scores else 0.5
    opp_elo_avg = sum(opp_elos) / len(opp_elos) if opp_elos else 1500
    return form, opp_elo_avg

# ---------- 界面布局 ----------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 比赛结果预测",
    "🏷️ 球队风格识别",
    "✏️ 手动录入比赛",
    "⚽ 球队阵容"
])

# ---------- 选项卡1：预测 ----------
with tab1:
    st.title("🏆 国际足球比赛结果预测（含中立场选项）")
    st.markdown("基于 Elo 评分 + XGBoost，支持中立场 / 友谊赛 / 近期状态与对手强度")
    st.success(f"已加载 {len(team_list)} 支国家队")

    col1, col2 = st.columns(2)
    with col1:
        home_team = st.selectbox("主队", team_list, key="home_team_select")
    with col2:
        away_team = st.selectbox("客队", team_list, key="away_team_select")

    neutral = st.radio("比赛场地", ("主客场制（有主场优势）", "中立场地（如世界杯决赛）"), key="neutral_radio")
    is_neutral = 1 if neutral == "中立场地（如世界杯决赛）" else 0
    is_friendly = st.checkbox("友谊赛（否则为正式比赛）", key="friendly_checkbox")

    home_elo_auto = elo_dict.get(home_team)
    away_elo_auto = elo_dict.get(away_team)

    with st.expander("🔧 高级模式：手动输入 Elo 评分（覆盖自动值）"):
        manual_mode = st.checkbox("使用手动输入的 Elo", key="manual_mode_checkbox")
        if manual_mode:
            col1, col2 = st.columns(2)
            with col1:
                home_elo_manual = st.number_input(
                    f"{home_team} Elo（手动）",
                    min_value=1000, max_value=2500,
                    value=int(home_elo_auto) if home_elo_auto else 1800,
                    step=10,
                    key="home_elo_manual"
                )
            with col2:
                away_elo_manual = st.number_input(
                    f"{away_team} Elo（手动）",
                    min_value=1000, max_value=2500,
                    value=int(away_elo_auto) if away_elo_auto else 1800,
                    step=10,
                    key="away_elo_manual"
                )
            home_elo = home_elo_manual
            away_elo = away_elo_manual
        else:
            home_elo = home_elo_auto
            away_elo = away_elo_auto

    if home_elo is None or away_elo is None:
        st.error("无法获取球队 Elo 值，请确保模型文件正确或手动输入")
    else:
        st.info(f"Elo: {home_team} {home_elo:.0f}  |  {away_team} {away_elo:.0f}")

        if st.button("预测", key="predict_button"):
            # ----- 基础特征 -----
            elo_diff = home_elo - away_elo
            home_advantage = (1 - is_neutral) * 100   # 与训练时固定 HCA=100 对齐

            # ----- 实时特征（近期状态 & 对手强度） -----
            home_form, home_opp_elo = get_live_features(home_team, elo_dict)
            away_form, away_opp_elo = get_live_features(away_team, elo_dict)

            # ----- 构造 10 个特征（顺序必须与训练时一致） -----
            X = pd.DataFrame([[
                home_elo, away_elo, elo_diff,
                int(is_friendly), is_neutral, home_advantage,
                home_form, away_form, home_opp_elo, away_opp_elo
            ]], columns=[
                'home_elo', 'away_elo', 'elo_diff',
                'is_friendly', 'neutral', 'home_advantage',
                'home_form', 'away_form', 'home_opp_elo', 'away_opp_elo'
            ])

            # ----- 预测 -----
            proba = model.predict_proba(X)[0]
            pred_idx = proba.argmax()
            result_code = le.inverse_transform([pred_idx])[0]
            result_map = {'H': '主队胜', 'A': '客队胜', 'D': '平局'}

            st.success(f"### 预测结果：{result_map[result_code]}")
            st.write("**详细概率：**")
            for idx, cls in enumerate(le.classes_):
                st.write(f"- {result_map[cls]}: {proba[idx]:.2%}")

            # ----- 预测分析 -----
            st.subheader("📊 预测分析")
            abs_diff = abs(elo_diff)
            if abs_diff > 100:
                strong = home_team if elo_diff > 0 else away_team
                weak = away_team if elo_diff > 0 else home_team
                st.write(f"• {strong} Elo 高出 {weak} 约 {abs_diff:.0f} 分，实力明显占优。")
            elif abs_diff > 30:
                strong = home_team if elo_diff > 0 else away_team
                weak = away_team if elo_diff > 0 else home_team
                st.write(f"• {strong} Elo 略高于 {weak}，差距约 {abs_diff:.0f} 分。")
            else:
                st.write(f"• 双方 Elo 非常接近，差距仅 {abs_diff:.0f} 分。")

            # 显示近期状态与对手强度（增加可解释性）
            st.write(f"• {home_team} 近5场胜率：{home_form:.2f}，对手平均 Elo：{home_opp_elo:.0f}")
            st.write(f"• {away_team} 近5场胜率：{away_form:.2f}，对手平均 Elo：{away_opp_elo:.0f}")

            if result_code == 'H':
                if elo_diff < 0:
                    st.write(f"• 尽管 {away_team} Elo 更高，但模型预测 {home_team} 获胜，可能由于近期状态或{'中立场地' if is_neutral else '主场优势'}等因素。")
                elif elo_diff > 0:
                    st.write(f"• {home_team} Elo 占优，加上{'中立场地' if is_neutral else '主场优势'}，预测主队获胜。")
                else:
                    st.write(f"• 双方 Elo 持平，{'中立场地' if is_neutral else '主场优势'}可能成为关键。")
            elif result_code == 'A':
                if elo_diff > 0:
                    st.write(f"• 尽管 {home_team} Elo 更高，但模型预测 {away_team} 获胜，可能由于近期状态或{'中立场地' if is_neutral else '客场作战'}等因素。")
                elif elo_diff < 0:
                    st.write(f"• {away_team} Elo 占优，且{'中立场地' if is_neutral else '客场作战'}，预测客队获胜。")
                else:
                    st.write(f"• 双方 Elo 持平，但{'中立场地' if is_neutral else '客场作战'}可能对客队有利。")
            else:
                st.write("• 双方实力接近，平局是合理结果。")

            # ----- 冷门预警 -----
            classes = list(le.classes_)
            home_prob = proba[classes.index('H')] if 'H' in classes else 0
            away_prob = proba[classes.index('A')] if 'A' in classes else 0
            if result_code == 'H' and home_prob < 0.6:
                st.warning("⚠️ 主队胜率不足六成，小心冷门！")
            elif result_code == 'A' and away_prob > 0.4:
                st.warning("🎲 客队有爆冷可能！")
            elif result_code == 'D' and max(home_prob, away_prob) < 0.45:
                st.info("🤝 双方实力非常均衡，平局合理。")

# ---------- 选项卡2：风格识别 ----------
with tab2:
    st.header("🏷️ 球队风格识别（基于聚类算法）")
    st.markdown("根据球队近10年的场均进球、失球、友谊赛比例、Elo评分等特征，自动划分风格类型。")
    if kmeans is None or team_clusters is None:
        st.error("未找到聚类模型文件。请先运行 team_clustering.py 生成文件。")
    else:
        team_list_cluster = team_clusters['team'].tolist()
        selected_team = st.selectbox("选择一支球队", team_list_cluster, key="style_team_select")
        if selected_team:
            cluster_id = team_clusters[team_clusters['team'] == selected_team]['cluster'].values[0]
            same_cluster = team_clusters[team_clusters['cluster'] == cluster_id]['team'].tolist()
            cluster_avg = team_clusters[team_clusters['cluster'] == cluster_id][
                ['avg_goals_scored', 'avg_goals_conceded', 'avg_goal_diff', 'friendly_ratio', 'elo']
            ].mean()
            if cluster_avg['avg_goals_scored'] > 1.8:
                style = "🔥 攻击型（进攻火力强）"
                icon = "⚡"
            elif cluster_avg['avg_goals_conceded'] < 0.9:
                style = "🛡️ 防守型（防守稳固）"
                icon = "🔒"
            elif cluster_avg['avg_goal_diff'] > 0.5:
                style = "⚖️ 攻守均衡（净胜球优势明显）"
                icon = "⚖️"
            else:
                style = "🐢 保守型（比赛节奏较慢）"
                icon = "🐢"
            st.success(f"### {icon} {selected_team} 的风格类型：**{style}**")
            st.write(f"**与 {selected_team} 风格相似的球队（共 {len(same_cluster)} 支）：**")
            cols = st.columns(5)
            for i, team in enumerate(same_cluster):
                cols[i % 5].write(f"• {team}")
            st.subheader("📊 该风格类型的平均数据")
            avg_df = pd.DataFrame({
                "指标": ["场均进球", "场均失球", "场均净胜球", "友谊赛比例", "Elo评分"],
                "平均值": [
                    f"{cluster_avg['avg_goals_scored']:.2f}",
                    f"{cluster_avg['avg_goals_conceded']:.2f}",
                    f"{cluster_avg['avg_goal_diff']:.2f}",
                    f"{cluster_avg['friendly_ratio']:.2%}",
                    f"{cluster_avg['elo']:.0f}"
                ]
            })
            st.table(avg_df)

# ---------- 选项卡3：手动录入 ----------
with tab3:
    st.header("✏️ 手动录入比赛结果")
    st.markdown("逐场填写比赛信息，可添加多场后再统一更新模型。")
    if 'pending_matches' not in st.session_state:
        st.session_state.pending_matches = []
    with st.form(key="manual_match_form"):
        col1, col2 = st.columns(2)
        with col1:
            date = st.date_input("比赛日期")
            home_team = st.selectbox("主队", team_list, key="manual_home")
            home_score = st.number_input("主队进球", min_value=0, step=1, key="manual_home_score")
        with col2:
            away_team = st.selectbox("客队", team_list, key="manual_away")
            away_score = st.number_input("客队进球", min_value=0, step=1, key="manual_away_score")
        tournament = st.text_input("赛事名称", "World Cup")
        neutral = st.checkbox("中立场地")
        submitted = st.form_submit_button("添加到待添加列表")
        if submitted:
            new_match = {
                'date': date.strftime('%Y-%m-%d'),
                'home_team': home_team,
                'away_team': away_team,
                'home_score': home_score,
                'away_score': away_score,
                'tournament': tournament,
                'neutral': str(neutral).upper(),
            }
            st.session_state.pending_matches.append(new_match)
            st.success(f"已添加 {home_team} {home_score}:{away_score} {away_team} 到列表。")
    if st.session_state.pending_matches:
        st.subheader(f"待添加的比赛 ({len(st.session_state.pending_matches)} 场)")
        pending_df = pd.DataFrame(st.session_state.pending_matches)
        st.dataframe(pending_df)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("清空列表"):
                st.session_state.pending_matches = []
                st.experimental_rerun()
        with col2:
            if st.button("确认添加并重训练模型"):
                df_old = pd.read_csv('results.csv')
                df_new = pd.DataFrame(st.session_state.pending_matches)
                old_cols = df_old.columns.tolist()
                for col in old_cols:
                    if col not in df_new.columns:
                        if col == 'neutral':
                            df_new[col] = 'FALSE'
                        else:
                            df_new[col] = ''
                df_new = df_new[old_cols]
                df_combined = pd.concat([df_old, df_new], ignore_index=True)
                df_combined = df_combined.drop_duplicates(subset=['date', 'home_team', 'away_team', 'home_score', 'away_score'])
                df_combined = df_combined.sort_values('date').reset_index(drop=True)
                df_combined.to_csv('results.csv', index=False)
                st.success(f"已合并 {len(df_new)} 条记录，总记录数 {len(df_combined)}")
                with st.spinner("正在重新训练模型，请稍候..."):
                    import subprocess, sys
                    result = subprocess.run([sys.executable, "train_self_elo.py"], capture_output=True, text=True)
                    if result.returncode == 0:
                        st.success("模型训练完成！预测已更新。请刷新页面或重新运行应用以加载新模型。")
                        st.cache_resource.clear()
                        st.session_state.pending_matches = []
                    else:
                        st.error(f"训练失败：\n{result.stderr}")
    else:
        st.info("暂无待添加的比赛，请填写上方表单添加。")

# ---------- 选项卡4：球队阵容 ----------
with tab4:
    st.header("⚽ 球队阵容一览")
    st.markdown("选择球队，查看其大名单（含中文名、位置、球衣号码）。")
    selected_team = st.selectbox("选择球队", team_list, key="squad_select")
    if selected_team:
        squad = load_squad(selected_team)
        if squad:
            st.subheader(f"{squad.get('country', selected_team)} 国家队")
            st.markdown(f"**主教练**：{squad.get('head_coach', '未知')}")
            players = squad.get('players', [])
            if players:
                df_players = pd.DataFrame(players)
                base_columns = ['name_cn', 'number', 'position']
                if 'name_en' in df_players.columns:
                    display_columns = ['name_cn', 'number', 'position', 'name_en']
                    df_players = df_players[display_columns]
                    df_players.columns = ['中文名', '球衣号', '场上位置', '英文名']
                else:
                    df_players = df_players[base_columns]
                    df_players.columns = ['中文名', '球衣号', '场上位置']
                st.dataframe(df_players, use_container_width=True)
            else:
                st.info("暂无球员数据")
        else:
            st.warning(f"未找到 {selected_team} 的阵容数据。你可以手动创建 `data/squads/{selected_team}.json` 文件来添加。")