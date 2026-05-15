# app.py - RixterProphet Analytics - Stock Edition
import os
import sys

# Pastikan current directory ada di path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings

from style import get_theme_css, apply_plot_style, get_insight_card, get_highlight_box
from models import VanillaLSTM, StackedLSTM, BidirectionalLSTM

warnings.filterwarnings('ignore')

# Set seed
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Page config
st.set_page_config(
    page_title="RixterProphet Analytics - Stock Edition",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== HELPER FUNCTIONS ====================
@st.cache_data(ttl=3600)
def download_data(ticker, start, end):
    """Download data dari Yahoo Finance dengan caching"""
    try:
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if df.empty:
            return None
        df = df.reset_index()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] if isinstance(col, tuple) and col[0] else col[1] for col in df.columns]
        rename_map = {}
        for col in df.columns:
            cl = str(col).lower()
            if 'date' in cl:
                rename_map[col] = 'Date'
            elif 'close' in cl:
                rename_map[col] = 'Close'
            elif 'high' in cl:
                rename_map[col] = 'High'
            elif 'low' in cl:
                rename_map[col] = 'Low'
            elif 'open' in cl:
                rename_map[col] = 'Open'
            elif 'volume' in cl:
                rename_map[col] = 'Volume'
        df = df.rename(columns=rename_map)
        df['Date'] = pd.to_datetime(df['Date'])
        for col in ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']:
            if col not in df.columns:
                df[col] = df.get('Close', 0) if col != 'Volume' else 0
        return df[['Date', 'Close', 'High', 'Low', 'Open', 'Volume']].dropna()
    except Exception as e:
        st.error(f"Download error: {e}")
        return None


def get_currency(ticker):
    """Deteksi mata uang berdasarkan suffix ticker"""
    ticker_upper = ticker.upper().strip()
    
    if ticker_upper.endswith('.JK') or ticker_upper.endswith('.JKX'):
        return 'IDR', 'Rp'
    if '.' not in ticker_upper or ticker_upper.endswith('.US'):
        return 'USD', '$'
    if ticker_upper.endswith('.SI'):
        return 'SGD', 'S$'
    if ticker_upper.endswith('.KL'):
        return 'MYR', 'RM'
    if ticker_upper.endswith('.T'):
        return 'JPY', '¥'
    if ticker_upper.endswith('.HK'):
        return 'HKD', 'HK$'
    if ticker_upper.endswith('.NS') or ticker_upper.endswith('.BO'):
        return 'INR', '₹'
    if ticker_upper.endswith('.AX'):
        return 'AUD', 'A$'
    if ticker_upper.endswith('.L') or ticker_upper.endswith('.IL'):
        return 'GBP', '£'
    
    european = ['.DE', '.F', '.PA', '.MI', '.MC', '.AS', '.BR', '.SW', '.ST', '.VI', '.HE', '.OL', '.CO']
    for suffix in european:
        if ticker_upper.endswith(suffix):
            return 'EUR', '€'
    
    if ticker_upper.endswith('.TO') or ticker_upper.endswith('.V'):
        return 'CAD', 'C$'
    if ticker_upper.endswith('.KS') or ticker_upper.endswith('.KQ'):
        return 'KRW', '₩'
    if ticker_upper.endswith('.TW') or ticker_upper.endswith('.TWO'):
        return 'TWD', 'NT$'
    if ticker_upper.endswith('.SA'):
        return 'BRL', 'R$'
    if ticker_upper.endswith('.SS') or ticker_upper.endswith('.SZ'):
        return 'CNY', '¥'
    
    return 'USD', '$'


def create_sequences(data, seq_length):
    """Membuat sequences untuk time series forecasting"""
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


def inverse_scale(value, scaler, n_features=5):
    """Inverse transform scaled value ke actual price"""
    dummy = np.zeros((1, n_features))
    dummy[0, 0] = value
    return scaler.inverse_transform(dummy)[0, 0]


def is_trading_day(date):
    """Cek apakah tanggal adalah hari trading (Senin-Jumat, bukan libur)"""
    if date.weekday() >= 5:
        return False
    holidays = [(1, 1), (5, 1), (8, 17), (12, 25)]
    for m, d in holidays:
        if date.month == m and date.day == d:
            return False
    return True


def get_next_trading_days(last_date, n_days=14):
    """Generate list of next trading days"""
    trading_days = []
    current = last_date + timedelta(days=1)
    while len(trading_days) < n_days:
        if is_trading_day(current):
            trading_days.append(current)
        current += timedelta(days=1)
    return trading_days


def train_model(model, train_loader, val_loader, epochs, lr=0.001, patience=10):
    """Training loop dengan early stopping"""
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        scheduler.step(val_loss)
        
        progress = (epoch + 1) / epochs
        progress_bar.progress(progress)
        status_text.text(f"Epoch {epoch+1}/{epochs} — Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                status_text.text(f"Early stopping triggered at epoch {epoch+1}")
                break
    
    progress_bar.empty()
    status_text.empty()
    if best_model_state:
        model.load_state_dict(best_model_state)
    return model, train_losses, val_losses, len(train_losses)


def calculate_technical_indicators(df):
    """Hitung technical indicators untuk insight tambahan"""
    indicators = {}
    
    recent = df.tail(30)
    indicators['current_price'] = df['Close'].iloc[-1]
    indicators['price_30d_ago'] = df['Close'].iloc[-30] if len(df) >= 30 else df['Close'].iloc[0]
    indicators['change_30d'] = ((indicators['current_price'] - indicators['price_30d_ago']) / indicators['price_30d_ago']) * 100
    
    indicators['ma_20'] = df['Close'].rolling(20).mean().iloc[-1]
    indicators['ma_50'] = df['Close'].rolling(50).mean().iloc[-1]
    indicators['ma_200'] = df['Close'].rolling(200).mean().iloc[-1] if len(df) >= 200 else None
    
    returns = df['Close'].pct_change().dropna()
    indicators['volatility_20d'] = returns.tail(20).std() * 100
    indicators['volatility_60d'] = returns.tail(60).std() * 100 if len(returns) >= 60 else indicators['volatility_20d']
    
    indicators['avg_volume_20d'] = df['Volume'].tail(20).mean()
    indicators['avg_volume_60d'] = df['Volume'].tail(60).mean() if len(df) >= 60 else indicators['avg_volume_20d']
    indicators['volume_ratio'] = indicators['avg_volume_20d'] / indicators['avg_volume_60d'] if indicators['avg_volume_60d'] > 0 else 1
    
    recent_low = recent['Low'].min()
    recent_high = recent['High'].max()
    indicators['support_30d'] = recent_low
    indicators['resistance_30d'] = recent_high
    
    price_range = recent_high - recent_low
    if price_range > 0:
        indicators['price_position'] = ((indicators['current_price'] - recent_low) / price_range) * 100
    else:
        indicators['price_position'] = 50
    
    highs = recent['High'].values
    lows = recent['Low'].values
    higher_highs = sum(1 for i in range(1, len(highs)) if highs[i] > highs[i-1])
    higher_lows = sum(1 for i in range(1, len(lows)) if lows[i] > lows[i-1])
    indicators['trend_strength'] = ((higher_highs + higher_lows) / (2 * (len(highs)-1))) * 100
    
    return indicators


def generate_insights(model_name, ticker, metrics, indicators, future_preds, future_dates, currency_symbol='Rp'):
    """Generate comprehensive insights dari hasil prediksi"""
    insights = []
    
    mape = metrics['mape']
    r2 = metrics['r2']
    
    if mape < 5:
        perf_rating = "SANGAT BAIK"
        perf_class = "positive"
        perf_desc = f"Model {model_name} menunjukkan performa sangat akurat dengan MAPE hanya {mape:.2f}%. Artinya, rata-rata error prediksi di data test kurang dari 5% dari harga aktual — sangat bisa diandalkan untuk proyeksi jangka pendek."
    elif mape < 10:
        perf_rating = "BAIK"
        perf_class = "positive"
        perf_desc = f"Model {model_name} bekerja dengan baik (MAPE {mape:.2f}%). Error prediksi rata-rata di bawah 10%, cukup akurat untuk memberikan gambaran arah pergerakan harga."
    elif mape < 20:
        perf_rating = "CUKUP"
        perf_class = "warning"
        perf_desc = f"Model {model_name} memiliki akurasi cukup (MAPE {mape:.2f}%). Masih bisa digunakan sebagai referensi, tapi perlu dikonfirmasi dengan analisis teknikal/fundamental lain. Volatilitas saham mungkin tinggi."
    else:
        perf_rating = "RENDAH"
        perf_class = "danger"
        perf_desc = f"Model {model_name} menunjukkan MAPE tinggi ({mape:.2f}%). Prediksi ini sebaiknya digunakan dengan sangat hati-hati. Data mungkin sangat volatile atau pola historis sulit ditangkap model."
    
    insights.append({
        'title': f'Kualitas Model: {perf_rating}',
        'content': perf_desc + f"<br><br>R-squared: <b>{r2:.4f}</b> — menunjukkan {'kemampuan model menjelaskan ' + str(int(r2*100)) + '% variasi harga' if r2 > 0 else 'model tidak lebih baik dari prediksi rata-rata'}.",
        'variant': perf_class
    })
    
    pos = indicators['price_position']
    if pos > 70:
        position_desc = f"Harga saat ini berada di <b>{pos:.0f}% dari range 30 hari</b> — mendekati <b>RESISTANCE</b> di {currency_symbol}{indicators['resistance_30d']:,.0f}. Waspada potensi pullback atau konsolidasi."
        position_class = "warning"
    elif pos < 30:
        position_desc = f"Harga saat ini berada di <b>{pos:.0f}% dari range 30 hari</b> — mendekati <b>SUPPORT</b> di {currency_symbol}{indicators['support_30d']:,.0f}. Berpotensi rebound jika support bertahan."
        position_class = "positive"
    else:
        position_desc = f"Harga saat ini berada di <b>mid-range</b> ({pos:.0f}%), di antara support {currency_symbol}{indicators['support_30d']:,.0f} dan resistance {currency_symbol}{indicators['resistance_30d']:,.0f}. Pergerakan masih dalam konsolidasi normal."
        position_class = "default"
    
    insights.append({
        'title': 'Posisi Harga Terkini',
        'content': position_desc,
        'variant': position_class
    })
    
    trend_strength = indicators['trend_strength']
    change_30d = indicators['change_30d']
    
    if change_30d > 5 and trend_strength > 60:
        trend_desc = f"<b>UPTREND KUAT</b> terdeteksi. Harga naik <b>{change_30d:+.1f}%</b> dalam 30 hari dengan kekuatan tren {trend_strength:.0f}%. Higher-highs dan higher-lows konsisten terbentuk."
        trend_class = "positive"
    elif change_30d > 0 and trend_strength > 50:
        trend_desc = f"<b>UPTREND MODERAT</b>. Kenaikan {change_30d:+.1f}% dalam 30 hari dengan kekuatan tren {trend_strength:.0f}%. Tren naik tapi belum terlalu kuat."
        trend_class = "positive"
    elif change_30d < -5 and trend_strength > 60:
        trend_desc = f"<b>DOWNTREND KUAT</b> terdeteksi. Harga turun <b>{change_30d:+.1f}%</b> dalam 30 hari. Penurunan konsisten — perlu kewaspadaan tinggi."
        trend_class = "danger"
    elif change_30d < 0 and trend_strength > 50:
        trend_desc = f"<b>DOWNTREND MODERAT</b>. Penurunan {change_30d:+.1f}% dalam 30 hari. Tren negatif mulai terbentuk."
        trend_class = "warning"
    else:
        trend_desc = f"<b>SIDEWAYS / KONSOLIDASI</b>. Perubahan 30 hari hanya {change_30d:+.1f}% dengan kekuatan tren rendah ({trend_strength:.0f}%). Pasar sedang mencari arah."
        trend_class = "default"
    
    insights.append({
        'title': 'Analisis Tren',
        'content': trend_desc + f"<br><br>MA20: {currency_symbol}{indicators['ma_20']:,.0f} | MA50: {currency_symbol}{indicators['ma_50']:,.0f}" + 
                  (f" | MA200: {currency_symbol}{indicators['ma_200']:,.0f}" if indicators['ma_200'] else ""),
        'variant': trend_class
    })
    
    vol_20 = indicators['volatility_20d']
    vol_60 = indicators['volatility_60d']
    
    if vol_20 > 3:
        vol_desc = f"<b>VOLATILITAS TINGGI</b>: {vol_20:.2f}% (20-hari). Pergerakan harga harian rata-rata signifikan — potensi gain/loss besar. "
        vol_class = "warning"
    elif vol_20 > 1.5:
        vol_desc = f"<b>VOLATILITAS MODERAT</b>: {vol_20:.2f}% (20-hari). "
        vol_class = "default"
    else:
        vol_desc = f"<b>VOLATILITAS RENDAH</b>: {vol_20:.2f}% (20-hari). Saham relatif stabil. "
        vol_class = "positive"
    
    if vol_20 > vol_60 * 1.3:
        vol_desc += "Volatilitas jangka pendek <b>meningkat</b> dibanding 60 hari terakhir — pasar sedang dinamis, katalis mungkin sedang bekerja."
    elif vol_20 < vol_60 * 0.7:
        vol_desc += "Volatilitas jangka pendek <b>menurun</b> — pasar mulai tenang setelah periode fluktuatif."
    else:
        vol_desc += "Volatilitas stabil dibanding periode sebelumnya."
    
    insights.append({
        'title': 'Volatilitas Pasar',
        'content': vol_desc,
        'variant': vol_class
    })
    
    future_start = future_preds[0]
    future_end = future_preds[-1]
    future_change = ((future_end - future_start) / future_start) * 100
    
    peaks = []
    troughs = []
    for i in range(1, len(future_preds)-1):
        if future_preds[i] > future_preds[i-1] and future_preds[i] > future_preds[i+1]:
            peaks.append((i, future_preds[i]))
        if future_preds[i] < future_preds[i-1] and future_preds[i] < future_preds[i+1]:
            troughs.append((i, future_preds[i]))
    
    if abs(future_change) > 5:
        fut_class = "positive" if future_change > 0 else "danger"
        fut_desc = f"Model memproyeksikan <b>{'KENAIKAN' if future_change > 0 else 'PENURUNAN'} SIGNIFIKAN</b> sebesar <b>{future_change:+.1f}%</b> dalam {len(future_preds)} hari ke depan. "
    elif abs(future_change) > 2:
        fut_class = "positive" if future_change > 0 else "warning"
        fut_desc = f"Proyeksi menunjukkan <b>{'kenaikan' if future_change > 0 else 'penurunan'} moderat</b> sebesar {future_change:+.1f}% dalam {len(future_preds)} hari. "
    else:
        fut_class = "default"
        fut_desc = f"Proyeksi relatif <b>flat</b> ({future_change:+.1f}%) — pasar diprediksi sideways/konsolidasi. "
    
    fut_desc += f"Range proyeksi: <b>{currency_symbol}{future_preds.min():,.0f} — {currency_symbol}{future_preds.max():,.0f}</b>."
    
    if peaks:
        peak_dates = [future_dates[p[0]].strftime('%d %b') for p in peaks[:3]]
        fut_desc += f"<br><br>Potensi puncak sekitar: {', '.join(peak_dates)}."
    if troughs:
        trough_dates = [future_dates[t[0]].strftime('%d %b') for t in troughs[:3]]
        fut_desc += f"<br><br>Potensi titik rendah sekitar: {', '.join(trough_dates)}."
    
    insights.append({
        'title': f'Proyeksi {len(future_preds)} Hari ke Depan',
        'content': fut_desc,
        'variant': fut_class
    })
    
    vol_ratio = indicators['volume_ratio']
    if vol_ratio > 1.3:
        vol_insight = f"Volume 20 hari terakhir <b>{((vol_ratio-1)*100):.0f}% lebih tinggi</b> dari rata-rata 60 hari — aktivitas meningkat signifikan. "
        if change_30d > 0:
            vol_insight += "Ini mendukung validitas uptrend (volume mengkonfirmasi harga)."
        elif change_30d < 0:
            vol_insight += "Volume tinggi saat turun bisa mengindikasikan distribusi/distribution day."
    elif vol_ratio < 0.7:
        vol_insight = f"Volume 20 hari <b>{((1-vol_ratio)*100):.0f}% lebih rendah</b> dari 60 hari — partisipasi pasar menurun, tren mungkin kehilangan momentum."
    else:
        vol_insight = "Volume perdagangan stabil — tidak ada anomali signifikan dalam aktivitas pasar."
    
    insights.append({
        'title': 'Analisis Volume',
        'content': vol_insight,
        'variant': 'default'
    })
    
    return insights


def plot_test_zoom(df, train_size, val_size, seq_len, y_test_actual, y_pred_test_actual,
                   model_name, ticker, mape_val, r2, currency_symbol='Rp',
                   future_dates_list=None, future_actual=None):
    """Plot zoom-in khusus data testing untuk melihat perbedaan actual vs predicted dengan jelas"""
    
    test_start_idx = train_size + val_size
    test_dates = df['Date'].iloc[test_start_idx:].values
    
    min_len = min(len(test_dates), len(y_test_actual), len(y_pred_test_actual))
    test_dates = test_dates[-min_len:]
    y_test_actual = y_test_actual[-min_len:]
    y_pred_test_actual = y_pred_test_actual[-min_len:]
    
    errors = np.abs(y_test_actual - y_pred_test_actual)
    mae_line = np.mean(errors)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 9), gridspec_kw={'height_ratios': [3, 1]})
    apply_plot_style(fig, [ax1, ax2])
    
    ax1.plot(test_dates, y_test_actual, '#1f77b4', label='Actual Price', linewidth=2.2, 
             marker='o', markersize=5, markerfacecolor='white', markeredgewidth=1.5)
    ax1.plot(test_dates, y_pred_test_actual, '#ff7f0e', label='Predicted Price', linewidth=2, 
             marker='s', markersize=5, markerfacecolor='white', markeredgewidth=1.5)
    
    if future_dates_list is not None and future_actual is not None:
        ax1.plot(future_dates_list, future_actual, '#2ca02c', label=f'Future Projection ({len(future_actual)} days)', 
                linewidth=3, marker='o', markersize=7, markerfacecolor='white', markeredgewidth=2)
        
        last_test_date = test_dates[-1]
        ax1.axvline(x=last_test_date, color='#666', linestyle='--', alpha=0.5, linewidth=1)
        ax1.text(last_test_date, ax1.get_ylim()[1]*0.95, 'Test | Future', ha='center', fontsize=9, color='#666')
    
    ax1.fill_between(test_dates, y_test_actual, y_pred_test_actual, alpha=0.15, 
                     color='#ff7f0e', label='Prediction Error Gap')
    
    max_err_idx = np.argmax(errors)
    y_max_err = max(y_test_actual[max_err_idx], y_pred_test_actual[max_err_idx])
    ax1.annotate(f'Max Error\n{currency_symbol}{errors[max_err_idx]:,.0f}',
                xy=(test_dates[max_err_idx], y_test_actual[max_err_idx]),
                xytext=(test_dates[max_err_idx], y_max_err * 1.03),
                arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5),
                fontsize=9, color='#e74c3c', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#e74c3c', alpha=0.8),
                ha='center')
    
    ax1.set_ylabel(f'Price ({currency_symbol})', fontweight='bold')
    ax1.set_title(f'Zoom: Test Data Only — {model_name} | {ticker}\nMAPE: {mape_val:.2f}% | R²: {r2:.4f} | Avg Error: {currency_symbol}{mae_line:,.0f}',
                  fontweight='bold', fontsize=13)
    
    handles, labels = ax1.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax1.legend(by_label.values(), by_label.keys(), loc='upper left', framealpha=0.9, fontsize=10)
    ax1.grid(True, alpha=0.4)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{currency_symbol}{x:,.0f}'))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
    
    colors = ['#e74c3c' if e > mae_line * 1.5 else '#f39c12' if e > mae_line else '#27ae60' for e in errors]
    ax2.bar(test_dates, errors, color=colors, alpha=0.85, width=0.8)
    ax2.axhline(y=mae_line, color='#333', linestyle='--', linewidth=1.5, label=f'Avg Error: {currency_symbol}{mae_line:,.0f}')
    ax2.set_ylabel(f'Absolute Error ({currency_symbol})', fontweight='bold')
    ax2.set_xlabel('Date', fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{currency_symbol}{x:,.0f}'))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
    
    legend_elements = [
        Patch(facecolor='#27ae60', alpha=0.85, label='Below Avg Error'),
        Patch(facecolor='#f39c12', alpha=0.85, label='Moderate Error (1x-1.5x Avg)'),
        Patch(facecolor='#e74c3c', alpha=0.85, label='High Error (>1.5x Avg)'),
        Patch(facecolor='none', edgecolor='#333', label=f'Avg Error Line ({currency_symbol}{mae_line:,.0f})')
    ]
    ax2.legend(handles=legend_elements, loc='upper right', fontsize=8, ncol=2)
    
    fig.autofmt_xdate()
    plt.tight_layout(pad=2)
    
    return fig


# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("Parameter")
    
    ticker = st.text_input("Ticker Saham", value="BBCA.JK", help="Format: KODE.JK (contoh: BBCA.JK, TLKM.JK)")
    
    currency_code, currency_symbol = get_currency(ticker)
    
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Mulai", value=datetime(2020, 1, 1))
    with col2:
        end_date = st.date_input("Akhir", value=datetime.now())
    
    st.markdown("---")
    st.subheader("Model & Training")
    
    model_type = st.selectbox("Arsitektur Model", ["Vanilla LSTM", "Stacked LSTM", "Bidirectional LSTM"], index=0)
    seq_len = st.selectbox("Sequence Length", [3, 5, 7, 10, 14, 20], index=3, help="Jumlah hari historis yang digunakan untuk 1 prediksi")
    epochs = st.slider("Epochs", 10, 200, 100, 10)
    batch_size = st.selectbox("Batch Size", [16, 32], index=0)
    hidden_units = st.slider("Hidden Units", 16, 256, 128, 8)
    lr = st.selectbox("Learning Rate", [0.01, 0.001, 0.0005], index=1, format_func=lambda x: f"{x:.4f}")
    
    st.markdown("---")
    st.subheader("Prediksi")
    future_days = st.slider("Jumlah Hari ke Depan", 5, 30, 14, 1)
    
    predict_btn = st.button("MULAI ANALISIS", type="primary", use_container_width=True)
    st.caption("Powered by PyTorch + Yahoo Finance")

# Apply theme
st.markdown(get_theme_css(), unsafe_allow_html=True)

# ==================== HEADER ====================
st.title("RixterProphet Analytics - Stock Edition")
st.caption("LSTM-Based Predictive Analytics Engine — Deep Insights, Clear Emphasis")

# ==================== MAIN LOGIC ====================
if predict_btn:
    try:
        # Re-detect currency di dalam predict_btn untuk memastikan nilai terbaru
        currency_code, currency_symbol = get_currency(ticker)
        
        with st.spinner("Mengunduh data dari Yahoo Finance..."):
            df = download_data(ticker, start_date, end_date)
            if df is None or len(df) < 100:
                st.error("Data tidak mencukupi. Minimal 100 baris data diperlukan untuk analisis yang valid.")
                st.stop()
        
        st.success(f"Data berhasil diunduh: **{len(df):,} baris** ({df['Date'].min().strftime('%d %b %Y')} — {df['Date'].max().strftime('%d %b %Y')}) | Mata uang: **{currency_code} ({currency_symbol})**")
        
        n = len(df)
        train_size = int(n * 0.7)
        val_size = int(n * 0.15)
        test_size = n - train_size - val_size
        
        indicators = calculate_technical_indicators(df)
        
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.subheader("Pembagian Data")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Training", f"{train_size:,} baris", f"{train_size/n*100:.0f}%")
        col2.metric("Validation", f"{val_size:,} baris", f"{val_size/n*100:.0f}%")
        col3.metric("Test", f"{test_size:,} baris", f"{test_size/n*100:.0f}%")
        col4.metric("Prediksi", f"{future_days} hari", "ke depan")
        
        with st.spinner("Memproses data & scaling..."):
            features = ['Close', 'High', 'Low', 'Open', 'Volume']
            data_full = df[features].values
            scaler = MinMaxScaler()
            scaled_full = scaler.fit_transform(data_full)
            
            scaled_train = scaled_full[:train_size]
            scaled_val = scaled_full[train_size-seq_len:train_size+val_size]
            scaled_test = scaled_full[train_size+val_size-seq_len:]
            
            X_train, y_train = create_sequences(scaled_train, seq_len)
            X_val, y_val = create_sequences(scaled_val, seq_len)
            X_test, y_test = create_sequences(scaled_test, seq_len)
            
            train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train).reshape(-1, 1))
            val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val).reshape(-1, 1))
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        with st.spinner("Membangun arsitektur model..."):
            if model_type == "Vanilla LSTM":
                model = VanillaLSTM(5, hidden_units, 1, 0.1)
            elif model_type == "Stacked LSTM":
                model = StackedLSTM(5, hidden_units, 2, 0.2)
            else:
                model = BidirectionalLSTM(5, hidden_units, 1, 0.1)
            
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        st.info(f"**{model_type}** | Total Parameters: **{total_params:,}** | Trainable: **{trainable_params:,}**")
        
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.subheader("Proses Training")
        
        model, train_losses, val_losses, actual_epochs = train_model(model, train_loader, val_loader, epochs, lr)
        st.success(f"Training selesai — **{actual_epochs} epochs** dijalankan")
        
        fig_loss, ax_loss = plt.subplots(figsize=(10, 3))
        apply_plot_style(fig_loss, ax_loss)
        ax_loss.plot(range(1, len(train_losses)+1), train_losses, 'b-', label='Train Loss', linewidth=1.5)
        ax_loss.plot(range(1, len(val_losses)+1), val_losses, 'r-', label='Val Loss', linewidth=1.5)
        ax_loss.set_xlabel('Epoch')
        ax_loss.set_ylabel('Loss (MSE)')
        ax_loss.set_title('Training & Validation Loss Curve', fontweight='bold')
        ax_loss.legend()
        ax_loss.grid(alpha=0.3)
        st.pyplot(fig_loss)
        
        with st.spinner("Menghasilkan prediksi pada data test..."):
            model.eval()
            X_test_t = torch.FloatTensor(X_test)
            X_train_t = torch.FloatTensor(X_train)
            X_val_t = torch.FloatTensor(X_val)
            
            with torch.no_grad():
                y_pred_test = model(X_test_t).numpy().flatten()
                y_pred_train = model(X_train_t).numpy().flatten()
                y_pred_val = model(X_val_t).numpy().flatten()
            
            y_test_actual = np.array([inverse_scale(v, scaler) for v in y_test])
            y_pred_test_actual = np.array([inverse_scale(v, scaler) for v in y_pred_test])
            y_train_actual = np.array([inverse_scale(v, scaler) for v in y_train])
            y_pred_train_actual = np.array([inverse_scale(v, scaler) for v in y_pred_train])
            y_val_actual = np.array([inverse_scale(v, scaler) for v in y_val])
            y_pred_val_actual = np.array([inverse_scale(v, scaler) for v in y_pred_val])
            
            mae = mean_absolute_error(y_test_actual, y_pred_test_actual)
            rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_test_actual))
            mape_val = np.mean(np.abs((y_test_actual - y_pred_test_actual) / y_test_actual)) * 100
            ss_res = np.sum((y_test_actual - y_pred_test_actual) ** 2)
            ss_tot = np.sum((y_test_actual - np.mean(y_test_actual)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.subheader("Metrik Performa Model")
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE (Mean Abs Error)", f"{currency_symbol} {mae:,.0f}")
        c2.metric("RMSE (Root Mean Sq)", f"{currency_symbol} {rmse:,.0f}")
        c3.metric("MAPE", f"{mape_val:.2f}%", delta="Baik" if mape_val < 10 else ("Cukup" if mape_val < 20 else "Tinggi"))
        c4.metric("R-squared", f"{r2:.4f}", delta="Good fit" if r2 > 0.7 else "Moderate")
        
        with st.spinner(f"Memprediksi {future_days} hari ke depan..."):
            last_sequence = scaled_full[-seq_len:]
            current_seq = torch.FloatTensor(last_sequence).unsqueeze(0)
            
            last_actual_price = y_test_actual[-1]
            daily_changes = np.diff(y_test_actual[-30:]) if len(y_test_actual) >= 30 else np.diff(y_test_actual)
            avg_change = np.mean(daily_changes)
            std_change = np.std(daily_changes)
            
            recent_data = df[features].iloc[-30:]
            avg_hcr = (recent_data['High'] / recent_data['Close']).mean()
            avg_lcr = (recent_data['Low'] / recent_data['Close']).mean()
            avg_ocr = (recent_data['Open'] / recent_data['Close']).mean()
            avg_vol = recent_data['Volume'].mean()
            
            future_preds = []
            model.eval()
            
            with torch.no_grad():
                for i in range(future_days):
                    pred_scaled = model(current_seq).item()
                    pred_actual = inverse_scale(pred_scaled, scaler)
                    
                    blend = min(0.5, i / future_days)
                    trend = last_actual_price + avg_change * (i + 1)
                    corrected = pred_actual * (1 - blend) + trend * blend
                    
                    max_ch = abs(avg_change) * 3 + std_change * 2
                    upper = min(last_actual_price + max_ch * (i+1), last_actual_price * 1.5)
                    lower = max(last_actual_price - max_ch * (i+1), last_actual_price * 0.5)
                    
                    final_price = np.clip(corrected, lower, upper)
                    future_preds.append(final_price)
                    
                    sc = (final_price - scaler.data_min_[0]) / (scaler.data_max_[0] - scaler.data_min_[0])
                    new_row = np.zeros((1, 5))
                    new_row[0, 0] = sc
                    new_row[0, 1] = sc * avg_hcr
                    new_row[0, 2] = sc * avg_lcr
                    new_row[0, 3] = sc * avg_ocr
                    new_row[0, 4] = (avg_vol - scaler.data_min_[4]) / (scaler.data_max_[4] - scaler.data_min_[4]) if scaler.data_max_[4] > scaler.data_min_[4] else 0.5
                    
                    last_sequence = np.vstack([last_sequence[1:], new_row])
                    current_seq = torch.FloatTensor(last_sequence).unsqueeze(0)
            
            future_actual = np.array(future_preds)
            last_date = df['Date'].max()
            future_dates_list = get_next_trading_days(last_date, future_days)
        
        # ========== VISUALIZATION: FULL OVERVIEW ==========
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.subheader(f"Grafik Prediksi — {model_type}")
        
        all_dates = np.concatenate([
            df['Date'].iloc[seq_len:train_size].values,
            df['Date'].iloc[train_size:train_size+val_size].values,
            df['Date'].iloc[train_size+val_size:].values
        ])
        all_actual = np.concatenate([y_train_actual, y_val_actual, y_test_actual])
        all_pred = np.concatenate([y_pred_train_actual, y_pred_val_actual, y_pred_test_actual])
        
        fig1, (ax1, ax_vol) = plt.subplots(2, 1, figsize=(18, 9),
                                            gridspec_kw={'height_ratios': [3.5, 1]},
                                            sharex=True)
        apply_plot_style(fig1, [ax1, ax_vol])
        
        ax1.plot(all_dates, all_actual, '#1f77b4', label='Actual Price', linewidth=1.8)
        ax1.plot(all_dates, all_pred, '#ff7f0e', label='Model Prediction', linewidth=1.2, alpha=0.7)
        
        ax1.plot(future_dates_list, future_actual, '#2ca02c', label=f'Future Projection ({future_days} days)',
                linewidth=3, marker='o', markersize=7, markerfacecolor='white', markeredgewidth=2)
        
        future_std = std_change * np.sqrt(np.arange(1, future_days+1))
        ax1.fill_between(future_dates_list,
                         future_actual - future_std,
                         future_actual + future_std,
                         alpha=0.15, color='green', label='Projection Band (±1σ)')
        
        test_start_date = df['Date'].iloc[train_size + val_size]
        ax1.axvspan(test_start_date, last_date, alpha=0.08, color='#ff7f0e', label='Test Period')
        
        ax1.axvline(x=last_date, color='#666', linestyle='--', alpha=0.5, linewidth=1)
        ax1.text(last_date, ax1.get_ylim()[1]*0.95, 'Past | Future', ha='center', fontsize=9, color='#666')
        
        ax1.set_title(f'{model_type} — {ticker} Price Prediction\nR²: {r2:.4f} | MAPE: {mape_val:.2f}%', fontweight='bold', fontsize=14)
        
        handles, labels = ax1.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax1.legend(by_label.values(), by_label.keys(), loc='upper left', framealpha=0.9)
        ax1.grid(alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{currency_symbol}{x:,.0f}'))
        
        ax_vol.bar(df['Date'], df['Volume'], color='#bdc3c7', alpha=0.7, width=1)
        ax_vol.set_ylabel('Volume', fontweight='bold')
        ax_vol.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e6:.0f}M' if x >= 1e6 else f'{x/1e3:.0f}K'))
        ax_vol.grid(alpha=0.3)
        ax_vol.axvspan(test_start_date, last_date, alpha=0.08, color='#ff7f0e')
        ax_vol.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        
        fig1.autofmt_xdate()
        st.pyplot(fig1)
        
        # ========== VISUALIZATION: TEST DATA ZOOM ==========
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.subheader(f"Zoom: Data Testing — Actual vs Predicted")
        
        st.caption(f"Periode Test: {df['Date'].iloc[train_size+val_size].strftime('%d %b %Y')} — {df['Date'].iloc[-1].strftime('%d %b %Y')} ({len(y_test_actual):,} data points)")
        
        fig_zoom = plot_test_zoom(
            df, train_size, val_size, seq_len,
            y_test_actual, y_pred_test_actual,
            model_type, ticker, mape_val, r2, currency_symbol,
            future_dates_list, future_actual
        )
        
        st.pyplot(fig_zoom)
        
        test_errors = np.abs(y_test_actual - y_pred_test_actual)
        max_err_idx = np.argmax(test_errors)
        min_err_idx = np.argmin(test_errors)
        
        test_col1, test_col2, test_col3, test_col4 = st.columns(4)
        test_col1.metric(
            "Rata-rata Error",
            f"{currency_symbol}{np.mean(test_errors):,.0f}",
            help="Rata-rata selisih absolut antara actual vs predicted di data test"
        )
        test_col2.metric(
            "Error Terbesar",
            f"{currency_symbol}{np.max(test_errors):,.0f}",
            delta=f"Actual: {currency_symbol}{y_test_actual[max_err_idx]:,.0f}",
            delta_color="off",
            help="Selisih terbesar antara actual vs predicted"
        )
        test_col3.metric(
            "Error Terkecil",
            f"{currency_symbol}{np.min(test_errors):,.0f}",
            delta=f"Actual: {currency_symbol}{y_test_actual[min_err_idx]:,.0f}",
            delta_color="off",
            help="Selisih terkecil — prediksi hampir sempurna"
        )
        test_col4.metric(
            "Std Dev Error",
            f"{currency_symbol}{np.std(test_errors):,.0f}",
            help="Variabilitas error — semakin kecil semakin konsisten"
        )

        # ========== VISUALIZATION: FUTURE PREDICTION ZOOM ==========
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.subheader(f"Zoom: Proyeksi {future_days} Hari ke Depan")
        
        st.caption(f"Proyeksi dari {future_dates_list[0].strftime('%d %b %Y')} hingga {future_dates_list[-1].strftime('%d %b %Y')} — {future_days} hari trading")
        
        future_start_price = future_actual[0]
        future_end_price = future_actual[-1]
        future_change_pct = ((future_end_price - future_start_price) / future_start_price) * 100
        future_min_price = future_actual.min()
        future_max_price = future_actual.max()
        future_min_idx = np.argmin(future_actual)
        future_max_idx = np.argmax(future_actual)
        
        fig_future, (ax_fut, ax_fut_bar) = plt.subplots(2, 1, figsize=(18, 8), 
                                                          gridspec_kw={'height_ratios': [3, 1]})
        apply_plot_style(fig_future, [ax_fut, ax_fut_bar])
        
        ax_fut.plot(future_dates_list, future_actual, '#2ca02c', linewidth=3, 
                    marker='o', markersize=9, markerfacecolor='white', markeredgewidth=2.5,
                    label=f'Projected Price ({future_days} days)')
        
        ax_fut.fill_between(future_dates_list, future_start_price, future_actual, 
                            alpha=0.2, color='#2ca02c', label='Change from Start')
        
        future_std = std_change * np.sqrt(np.arange(1, future_days+1))
        ax_fut.fill_between(future_dates_list,
                           future_actual - future_std,
                           future_actual + future_std,
                           alpha=0.1, color='green', label='Projection Band (±1σ)')
        
        ax_fut.axhline(y=future_start_price, color='#666', linestyle='--', linewidth=1.2, alpha=0.7,
                      label=f'Starting Price: {currency_symbol}{future_start_price:,.0f}')
        
        ax_fut.annotate(f'High\n{currency_symbol}{future_max_price:,.0f}',
                       xy=(future_dates_list[future_max_idx], future_max_price),
                       xytext=(future_dates_list[future_max_idx], future_max_price * 1.01),
                       arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1.5),
                       fontsize=10, color='#27ae60', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#27ae60', alpha=0.85),
                       ha='center')
        
        ax_fut.annotate(f'Low\n{currency_symbol}{future_min_price:,.0f}',
                       xy=(future_dates_list[future_min_idx], future_min_price),
                       xytext=(future_dates_list[future_min_idx], future_min_price * 0.99),
                       arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5),
                       fontsize=10, color='#e74c3c', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#e74c3c', alpha=0.85),
                       ha='center')
        
        ax_fut.annotate(f'End\n{currency_symbol}{future_end_price:,.0f}\n({future_change_pct:+.1f}%)',
                       xy=(future_dates_list[-1], future_end_price),
                       xytext=(future_dates_list[-1], future_end_price * 1.015),
                       arrowprops=dict(arrowstyle='->', color='#1f77b4', lw=1.5),
                       fontsize=10, color='#1f77b4', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#1f77b4', alpha=0.85),
                       ha='center')
        
        step = max(1, future_days // 7)
        for i in range(0, future_days, step):
            ax_fut.text(future_dates_list[i], future_actual[i] * 1.005, 
                       f'{currency_symbol}{future_actual[i]:,.0f}',
                       fontsize=8, ha='center', color='#333', alpha=0.9)
        
        ax_fut.set_ylabel(f'Projected Price ({currency_symbol})', fontweight='bold')
        ax_fut.set_title(f'Future Price Projection — {ticker}\n{future_days} Trading Days | '
                        f'Start: {currency_symbol}{future_start_price:,.0f} → End: {currency_symbol}{future_end_price:,.0f} '
                        f'({future_change_pct:+.1f}%)',
                        fontweight='bold', fontsize=13)
        
        handles_fut, labels_fut = ax_fut.get_legend_handles_labels()
        by_label_fut = dict(zip(labels_fut, handles_fut))
        ax_fut.legend(by_label_fut.values(), by_label_fut.keys(), loc='upper left', framealpha=0.9, fontsize=9)
        ax_fut.grid(True, alpha=0.4)
        ax_fut.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{currency_symbol}{x:,.0f}'))
        ax_fut.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
        
        daily_changes_future = np.diff(future_actual)
        daily_changes_pct = (daily_changes_future / future_actual[:-1]) * 100
        
        change_dates = future_dates_list[1:]
        
        colors_fut = ['#27ae60' if c >= 0 else '#e74c3c' for c in daily_changes_future]
        ax_fut_bar.bar(change_dates, daily_changes_future, color=colors_fut, alpha=0.85, width=0.7)
        ax_fut_bar.axhline(y=0, color='#333', linewidth=0.8)
        
        for i, (date, ch_pct) in enumerate(zip(change_dates, daily_changes_pct)):
            y_pos = daily_changes_future[i] + (max(daily_changes_future)*0.05 if daily_changes_future[i] >= 0 else min(daily_changes_future)*0.05)
            va = 'bottom' if daily_changes_future[i] >= 0 else 'top'
            ax_fut_bar.text(date, y_pos, f'{ch_pct:+.1f}%', 
                          fontsize=7.5, ha='center', va=va, 
                          color='#27ae60' if ch_pct >= 0 else '#e74c3c', fontweight='bold')
        
        ax_fut_bar.set_ylabel(f'Daily Change ({currency_symbol})', fontweight='bold')
        ax_fut_bar.set_xlabel('Date', fontweight='bold')
        ax_fut_bar.grid(True, alpha=0.3, axis='y')
        ax_fut_bar.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{currency_symbol}{x:,.0f}'))
        ax_fut_bar.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        
        from matplotlib.patches import Patch
        legend_fut = [
            Patch(facecolor='#27ae60', alpha=0.85, label='Up Day'),
            Patch(facecolor='#e74c3c', alpha=0.85, label='Down Day')
        ]
        ax_fut_bar.legend(handles=legend_fut, loc='upper right', fontsize=8)
        
        fig_future.autofmt_xdate()
        plt.tight_layout(pad=2)
        st.pyplot(fig_future)
        
        fut_col1, fut_col2, fut_col3, fut_col4 = st.columns(4)
        fut_col1.metric("Harga Awal", f"{currency_symbol}{future_start_price:,.0f}")
        fut_col2.metric("Harga Akhir", f"{currency_symbol}{future_end_price:,.0f}", delta=f"{future_change_pct:+.1f}%")
        fut_col3.metric("Range Proyeksi", f"{currency_symbol}{future_max_price - future_min_price:,.0f}",
                       delta=f"Low: {currency_symbol}{future_min_price:,.0f} / High: {currency_symbol}{future_max_price:,.0f}",
                       delta_color="off")
        fut_col4.metric("Rata-rata Perubahan", f"{currency_symbol}{np.mean(np.abs(daily_changes_future)):,.0f}/hari")
        
        # ========== FUTURE PREDICTION TABLE ==========
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.subheader(f"Tabel Proyeksi {future_days} Hari ke Depan")
        
        pred_data = []
        for i, (date, price) in enumerate(zip(future_dates_list, future_actual)):
            day_names = {0: 'Senin', 1: 'Selasa', 2: 'Rabu', 3: 'Kamis', 4: 'Jumat'}
            day_id = day_names.get(date.weekday(), '')
            
            if i == 0:
                ch_str = "—"
                ch_pct = 0
            else:
                ch_pct = ((price - future_actual[0]) / future_actual[0]) * 100
                ch_str = f"{ch_pct:+.2f}%"
            
            if ch_pct > 0:
                ch_html = f'<span style="color:#27ae60;font-weight:600;">{ch_str}</span>'
            elif ch_pct < 0:
                ch_html = f'<span style="color:#e74c3c;font-weight:600;">{ch_str}</span>'
            else:
                ch_html = ch_str
            
            pred_data.append({
                'Hari ke': i+1,
                'Tanggal': date.strftime('%d %b %Y'),
                'Hari': day_id,
                'Prediksi Harga': f"{currency_symbol}{price:,.0f}",
                'Perubahan': ch_html
            })
        
        pred_df = pd.DataFrame(pred_data)
        st.markdown(
            f"""<div class="prediction-table">{pred_df.to_html(index=False, escape=False)}</div>""",
            unsafe_allow_html=True
        )
        
        # ========== INSIGHTS & EMPHASIS ==========
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.header("Insight & Analisis Mendalam")
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'mape': mape_val,
            'r2': r2
        }
        
        insights = generate_insights(model_type, ticker, metrics, indicators, future_actual, future_dates_list, currency_symbol)
        
        future_change = ((future_actual[-1] - future_actual[0]) / future_actual[0]) * 100
        
        st.subheader("Ringkasan Eksekutif")
        
        emph_col1, emph_col2, emph_col3 = st.columns(3)
        
        with emph_col1:
            st.markdown(
                get_highlight_box(
                    f"{future_change:+.1f}%",
                    f"Proyeksi {future_days} Hari",
                    "up" if future_change > 2 else ("down" if future_change < -2 else "neutral")
                ),
                unsafe_allow_html=True
            )
        
        with emph_col2:
            st.markdown(
                get_highlight_box(
                    f"{mape_val:.1f}%",
                    "Tingkat Error (MAPE)",
                    "up" if mape_val < 10 else ("down" if mape_val > 20 else "neutral")
                ),
                unsafe_allow_html=True
            )
        
        with emph_col3:
            st.markdown(
                get_highlight_box(
                    f"{indicators['volatility_20d']:.2f}%",
                    "Volatilitas (20 Hari)",
                    "up" if indicators['volatility_20d'] < 1.5 else ("down" if indicators['volatility_20d'] > 3 else "neutral")
                ),
                unsafe_allow_html=True
            )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.subheader("Analisis Detail")
        
        for i in range(0, len(insights), 2):
            col1, col2 = st.columns(2)
            with col1:
                ins = insights[i]
                st.markdown(get_insight_card(ins['title'], ins['content'], ins['variant']), unsafe_allow_html=True)
            with col2:
                if i + 1 < len(insights):
                    ins = insights[i+1]
                    st.markdown(get_insight_card(ins['title'], ins['content'], ins['variant']), unsafe_allow_html=True)
        
        # ========== DISCLAIMER ==========
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="note-box">
            <b>Disclaimer:</b> Prediksi ini dihasilkan oleh model machine learning dan hanya bersifat informatif. 
            Hasil prediksi <b>bukan merupakan rekomendasi investasi</b>. Selalu lakukan riset mandiri dan konsultasikan 
            dengan profesional keuangan sebelum membuat keputusan investasi. Performa masa lalu tidak menjamin hasil di masa depan.
        </div>
        """, unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Terjadi kesalahan: {str(e)}")
        with st.expander("Detail Error (untuk debugging)"):
            import traceback
            st.code(traceback.format_exc())

else:
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        ### Selamat Datang di RixterProphet Analytics - Stock Edition
        
        Platform prediksi harga saham berbasis **Deep Learning (LSTM)** yang memberikan 
        analisis mendalam dengan penekanan pada insight yang actionable.
        
        #### Fitur Utama:
        - **3 Arsitektur LSTM**: Vanilla, Stacked, dan Bidirectional
        - **Technical Indicators**: Support/Resistance, MA, Volatilitas, Volume Analysis
        - **Deep Insights**: 6 kategori analisis otomatis
        - **Clear Emphasis**: Highlight pada metrik kunci & proyeksi
        - **Test Data Zoom**: Grafik khusus untuk melihat akurasi prediksi
        - **Visualisasi Profesional**: Grafik interaktif dengan projection band
        """)
    
    with col2:
        st.markdown("""
        #### Cara Menggunakan:
        
        1. **Masukkan Ticker** (contoh: `BBCA.JK`, `TLKM.JK`, `ASII.JK`)
        2. **Pilih Rentang Tanggal** data historis
        3. **Konfigurasi Model** (atau gunakan default)
        4. **Tentukan Jumlah Hari** untuk prediksi
        5. **Klik "Mulai Analisis"**
        
        ---
        
        #### Contoh Ticker IDX:
        | Sektor | Ticker |
        |--------|--------|
        | Perbankan | `BBCA.JK`, `BBRI.JK`, `BMRI.JK` |
        | Telekomunikasi | `TLKM.JK` |
        | Otomotif | `ASII.JK` |
        | Teknologi | `GOTO.JK`, `BUKA.JK` |
        | Energi | `ADRO.JK`, `PTBA.JK` |
        """)
    
    st.info("""
    **Siap memulai?** Konfigurasi parameter di sidebar kiri, lalu klik **MULAI ANALISIS**.
    
    Model akan otomatis mengunduh data, melatih LSTM, dan menghasilkan prediksi beserta insight mendalam.
    """)
