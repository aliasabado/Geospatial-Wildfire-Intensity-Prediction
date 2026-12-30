import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

predicted_fires  = pd.read_csv('predictions/frp_predictions.csv')

predicted_fires['LOCAL_DATE'] = pd.to_datetime(
    predicted_fires[['year', 'month', 'day']]
)
plot_df = predicted_fires[['LOCAL_DATE', 'frp', 'predicted_frp']]

# Calculate daily average FRP
daily_frp = (
    plot_df.groupby('LOCAL_DATE')[['frp', 'predicted_frp']]
    .mean()
    .reset_index()
)

################################## GRAPH 1: INDIVIDUAL ACTUAL VS DAILY PREDICTED ##################################

plt.figure(figsize=(15, 6))
plt.scatter(
    plot_df['LOCAL_DATE'],
    plot_df['frp'],
    label='Actual FRP',
    alpha=0.5,
    s=15
)
plt.plot(
    daily_frp['LOCAL_DATE'],
    daily_frp['predicted_frp'],
    label='Daily Average Predicted FRP',
    alpha=0.8,
    color='orange'
)

plt.title('Actual Points vs. Daily Predicted FRP (2025)')
plt.xlabel('Date')
plt.ylabel('FRP (MW)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('graphs/actual_points_vs_daily_predicted_frp_2025.png', dpi=300, bbox_inches='tight')
# plt.show()

################################## GRAPH 2: DAILY AVERAGE ACTUAL VS PREDICTED ##################################

plt.figure(figsize=(15, 6))
plt.plot(
    daily_frp['LOCAL_DATE'],
    daily_frp['frp'],
    label='Daily Average Actual FRP',
    alpha=0.8
)
plt.plot(
    daily_frp['LOCAL_DATE'],
    daily_frp['predicted_frp'],
    label='Daily Average Predicted FRP',
    alpha=0.8
)

plt.title('Daily Avg Actual vs. Predicted FRP (2025)')
plt.xlabel('Date')
plt.ylabel('Average FRP (MW)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('graphs/daily_average_actual_vs_predicted_frp_2025.png', dpi=300, bbox_inches='tight')
# plt.show()

################################## GRAPH 3: ACTUAL FIRE POINTS VS PREDICTED FIRE POINTS ON MAP ##################################

# Calculate opacity for actual FRP
actual_min = predicted_fires['frp'].min()
actual_max = predicted_fires['frp'].max()

if actual_max == actual_min:
    actual_opacity = np.full(len(predicted_fires), 0.5)
else:
    actual_opacity = 0.1 + 0.9 * (
        (predicted_fires['frp'] - actual_min) / (actual_max - actual_min)
    )

# Calculate opacity for predicted FRP
pred_min = predicted_fires['predicted_frp'].min()
pred_max = predicted_fires['predicted_frp'].max()

if pred_max == pred_min:
    predicted_opacity = np.full(len(predicted_fires), 0.5)
else:
    predicted_opacity = 0.1 + 0.9 * (
        (predicted_fires['predicted_frp'] - pred_min) / (pred_max - pred_min)
    )

# Side-by-side plots
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Actual FRP
axes[0].scatter(
    predicted_fires['longitude'],
    predicted_fires['latitude'],
    s=2,
    alpha=actual_opacity,
    color='red'
)
axes[0].set_title('Actual FRP (2025)')
axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')
axes[0].grid(alpha=0.2)

# Predicted FRP
axes[1].scatter(
    predicted_fires['longitude'],
    predicted_fires['latitude'],
    s=2,
    alpha=predicted_opacity,
    color='blue'
)
axes[1].set_title('Predicted FRP (2025)')
axes[1].set_xlabel('Longitude')
axes[1].set_ylabel('Latitude')
axes[1].grid(alpha=0.2)

fig.suptitle('Geographic Distribution of Actual vs. Predicted FRP in BC', fontsize=16)

plt.tight_layout()
plt.savefig('graphs/actual_vs_predicted_frp_map_2025.png', dpi=300, bbox_inches='tight')
# plt.show()