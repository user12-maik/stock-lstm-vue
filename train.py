# 这是文件：train.py
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 一个简单的演示逻辑，证明模型能跑
print("=== LSTM 股票预测模型演示 ===")
print("正在生成模拟数据...")

# 模拟生成100天数据
data = pd.DataFrame({
    'date': pd.date_range(start='2023-01-01', periods=100),
    'close': np.random.uniform(10, 50, 100) # 模拟收盘价
})

# 简单预处理
prices = data['close'].values.reshape(-1, 1)
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_prices = scaler.fit_transform(prices)

# 构建训练数据
def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

sequence_length = 10
X, y = create_sequences(scaled_prices, sequence_length)

# 构建 LSTM 模型
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(LSTM(50))
model.add(Dense(1))
model.compile(loss='mean_squared_error', optimizer='adam')

print("模型结构构建完成，开始训练...")
# 训练少量 epochs 演示流程
history = model.fit(X, y, epochs=5, batch_size=32, verbose=1)

print("=== 训练完成！这证明 CI/CD 流程已经跑通了！ ===")