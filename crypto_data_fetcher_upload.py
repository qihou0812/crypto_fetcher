import pandas as pd
import numpy as np
import requests
import json
from datetime import datetime, timedelta
import time
import hmac
import hashlib
from urllib.parse import urlencode

class CryptoDataFetcher:
    def __init__(self):
        self.base_url = "https://api.binance.com/api/v3"
        self.api_key = ""
        self.secret_key = ""
        self.focus_coins = [
            'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'DOGEUSDT', 'PEPEUSDT'
        ]
    
    def _generate_signature(self, query_string):
        """生成API签名"""
        return hmac.new(
            self.secret_key.encode('utf-8'),
            query_string.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
    
    def _get_headers(self):
        """获取请求头"""
        return {
            'X-MBX-APIKEY': self.api_key,
            'Content-Type': 'application/json'
        }
    
    def test_api_connection(self):
        """测试API连接"""
        try:
            url = f"{self.base_url}/ping"
            headers = self._get_headers()
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                print("✅ API连接成功！")
                return True
            else:
                print(f"❌ API连接失败，状态码: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ API连接测试失败: {e}")
            return False
    
    def get_focus_coins_info(self):
        """获取关注币种的基本信息"""
        try:
            url = f"{self.base_url}/ticker/24hr"
            headers = self._get_headers()
            response = requests.get(url, headers=headers)
            data = response.json()
            
            # 筛选我们关注的币种
            target_coins = []
            for coin in data:
                if coin['symbol'] in self.focus_coins:
                    target_coins.append({
                        'symbol': coin['symbol'],
                        'price': float(coin['lastPrice']),
                        'change_24h': float(coin['priceChangePercent']),
                        'volume_24h': float(coin['volume']),
                        'rank': self.focus_coins.index(coin['symbol']) + 1
                    })
            
            return sorted(target_coins, key=lambda x: x['rank'])
        except Exception as e:
            print(f"获取币种信息失败: {e}")
            return []
    
    def get_klines_data(self, symbol, interval, limit=100):
        """获取K线数据"""
        try:
            url = f"{self.base_url}/klines"
            params = {
                'symbol': symbol,
                'interval': interval,
                'limit': limit
            }
            headers = self._get_headers()
            response = requests.get(url, params=params, headers=headers)
            data = response.json()
            
            df = pd.DataFrame(data, columns=[
                'Open_time', 'Open', 'High', 'Low', 'Close', 'Volume',
                'Close_time', 'Quote_asset_volume', 'Number_of_trades',
                'Taker_buy_base_asset_volume', 'Taker_buy_quote_asset_volume', 'Ignore'
            ])
            
            # 转换数据类型
            df['Open_time'] = pd.to_datetime(df['Open_time'], unit='ms')
            df['Close_time'] = pd.to_datetime(df['Close_time'], unit='ms')
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                df[col] = df[col].astype(float)
            
            df.set_index('Open_time', inplace=True)
            return df[['Open', 'High', 'Low', 'Close', 'Volume']]
            
        except Exception as e:
            print(f"获取{symbol}的{interval}数据失败: {e}")
            return None
    
    def calculate_indicators(self, df):
        """计算技术指标"""
        if df is None or len(df) < 50:
            return None
            
        # 布林线 (20周期, 2倍标准差)
        df['SMA20'] = df['Close'].rolling(window=20).mean()
        df['BB_Upper'] = df['SMA20'] + (df['Close'].rolling(window=20).std() * 2)
        df['BB_Lower'] = df['SMA20'] - (df['Close'].rolling(window=20).std() * 2)
        df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
        
        # RSI (14周期)
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        df['EMA12'] = df['Close'].ewm(span=12).mean()
        df['EMA26'] = df['Close'].ewm(span=26).mean()
        df['MACD'] = df['EMA12'] - df['EMA26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        # 成交量移动平均
        df['Volume_MA20'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA20']
        
        # 计算支撑阻力位
        df = self.calculate_support_resistance(df)
        
        # 计算成交量分布
        df = self.calculate_volume_profile(df)
        
        return df
    
    def calculate_support_resistance(self, df):
        """计算支撑阻力位"""
        if df is None or len(df) < 20:
            return df
            
        # 枢轴点计算（基于前一个周期）
        df['Pivot'] = (df['High'].shift(1) + df['Low'].shift(1) + df['Close'].shift(1)) / 3
        df['R1'] = 2 * df['Pivot'] - df['Low'].shift(1)
        df['S1'] = 2 * df['Pivot'] - df['High'].shift(1)
        df['R2'] = df['Pivot'] + (df['High'].shift(1) - df['Low'].shift(1))
        df['S2'] = df['Pivot'] - (df['High'].shift(1) - df['Low'].shift(1))
        
        # 斐波那契回撤位（基于最近20个周期的最高点和最低点）
        df['High_20'] = df['High'].rolling(window=20).max()
        df['Low_20'] = df['Low'].rolling(window=20).min()
        df['Fib_Range'] = df['High_20'] - df['Low_20']
        
        # 斐波那契回撤位
        df['Fib_23.6'] = df['High_20'] - (df['Fib_Range'] * 0.236)
        df['Fib_38.2'] = df['High_20'] - (df['Fib_Range'] * 0.382)
        df['Fib_50.0'] = df['High_20'] - (df['Fib_Range'] * 0.500)
        df['Fib_61.8'] = df['High_20'] - (df['Fib_Range'] * 0.618)
        df['Fib_78.6'] = df['High_20'] - (df['Fib_Range'] * 0.786)
        
        # 关键支撑阻力位（基于近期波段高低点）
        df['Resistance_1'] = df['High'].rolling(window=10).max()
        df['Resistance_2'] = df['High'].rolling(window=20).max()
        df['Support_1'] = df['Low'].rolling(window=10).min()
        df['Support_2'] = df['Low'].rolling(window=20).min()
        
        return df
    
    def calculate_volume_profile(self, df):
        """计算成交量分布"""
        if df is None or len(df) < 20:
            return df
            
        # 成交量加权平均价格 (VWAP)
        df['VWAP'] = (df['Volume'] * (df['High'] + df['Low'] + df['Close']) / 3).rolling(window=20).sum() / df['Volume'].rolling(window=20).sum()
        
        # 成交量密集区 (HVN) - 基于成交量加权价格
        df['Volume_Price'] = (df['High'] + df['Low'] + df['Close']) / 3
        df['Volume_Weighted_Price'] = df['Volume'] * df['Volume_Price']
        
        # 控制点 (POC) - 成交量最大的价格区域
        df['POC'] = df['Volume_Weighted_Price'].rolling(window=20).sum() / df['Volume'].rolling(window=20).sum()
        
        # 成交量相对强度
        df['Volume_Strength'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
        
        return df
    
    def analyze_bollinger_patterns(self, df):
        """分析布林线形态"""
        if df is None or len(df) < 20:
            return "数据不足"
            
        latest = df.iloc[-1]
        current_price = latest['Close']
        upper_band = latest['BB_Upper']
        lower_band = latest['BB_Lower']
        middle_band = latest['SMA20']
        bb_width = latest['BB_Width']
        
        # 布林线收缩/扩张
        bb_width_trend = df['BB_Width'].tail(5).pct_change().mean()
        if bb_width_trend > 0.05:
            bb_pattern = f"布林线扩张 ({bb_width_trend*100:+.1f}%)"
        elif bb_width_trend < -0.05:
            bb_pattern = f"布林线收缩 ({bb_width_trend*100:+.1f}%)"
        else:
            bb_pattern = f"布林线平稳 ({bb_width_trend*100:+.1f}%)"
        
        # 价格与布林线关系（数字化）
        price_to_upper = ((current_price - upper_band) / upper_band) * 100
        price_to_lower = ((current_price - lower_band) / lower_band) * 100
        price_to_middle = ((current_price - middle_band) / middle_band) * 100
        
        if current_price > upper_band:
            price_bb = f"价格突破上轨 (+{price_to_upper:.2f}%)"
        elif current_price < lower_band:
            price_bb = f"价格跌破下轨 ({price_to_lower:.2f}%)"
        elif current_price > middle_band:
            price_bb = f"价格在中轨上方 (+{price_to_middle:.2f}%)"
        else:
            price_bb = f"价格在中轨下方 ({price_to_middle:.2f}%)"
        
        # 布林线宽度和轨道信息
        bb_width_info = f"宽度: {bb_width:.4f}"
        bb_bands_info = f"上轨: {upper_band:.4f}, 中轨: {middle_band:.4f}, 下轨: {lower_band:.4f}"
        
        return f"{bb_pattern}, {price_bb}, {bb_width_info}, {bb_bands_info}"
    
    def analyze_rsi_signals(self, df):
        """分析RSI信号"""
        if df is None or len(df) < 14:
            return "数据不足"
            
        latest_rsi = df['RSI'].iloc[-1]
        prev_rsi = df['RSI'].iloc[-2]
        rsi_trend = latest_rsi - prev_rsi
        
        # RSI趋势方向
        if rsi_trend > 1:
            trend_direction = "上升"
        elif rsi_trend < -1:
            trend_direction = "下降"
        else:
            trend_direction = "平稳"
        
        # 超买超卖程度量化
        if latest_rsi > 70:
            overbought_level = (latest_rsi - 70) / 30 * 100  # 超买程度百分比
            return f"RSI超买 ({latest_rsi:.1f}, 超买程度: {overbought_level:.1f}%, 趋势: {trend_direction})"
        elif latest_rsi < 30:
            oversold_level = (30 - latest_rsi) / 30 * 100  # 超卖程度百分比
            return f"RSI超卖 ({latest_rsi:.1f}, 超卖程度: {oversold_level:.1f}%, 趋势: {trend_direction})"
        elif latest_rsi > 50:
            return f"RSI偏强 ({latest_rsi:.1f}, 趋势: {trend_direction})"
        else:
            return f"RSI偏弱 ({latest_rsi:.1f}, 趋势: {trend_direction})"
    
    def analyze_macd_signals(self, df):
        """分析MACD信号"""
        if df is None or len(df) < 26:
            return "数据不足"
            
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        macd_value = latest['MACD']
        signal_value = latest['MACD_Signal']
        histogram = latest['MACD_Histogram']
        
        # MACD与信号线差值
        macd_diff = macd_value - signal_value
        macd_diff_pct = (macd_diff / abs(signal_value)) * 100 if signal_value != 0 else 0
        
        # 柱状图变化
        prev_histogram = prev['MACD_Histogram']
        histogram_change = histogram - prev_histogram
        histogram_change_pct = (histogram_change / abs(prev_histogram)) * 100 if prev_histogram != 0 else 0
        
        # MACD交叉信号（数字化）
        if latest['MACD'] > latest['MACD_Signal'] and prev['MACD'] <= prev['MACD_Signal']:
            return f"MACD金叉 (MACD: {macd_value:.4f}, 信号线: {signal_value:.4f}, 差值: {macd_diff:.4f}, 柱状图: {histogram:.4f}, 变化: {histogram_change_pct:+.1f}%)"
        elif latest['MACD'] < latest['MACD_Signal'] and prev['MACD'] >= prev['MACD_Signal']:
            return f"MACD死叉 (MACD: {macd_value:.4f}, 信号线: {signal_value:.4f}, 差值: {macd_diff:.4f}, 柱状图: {histogram:.4f}, 变化: {histogram_change_pct:+.1f}%)"
        elif latest['MACD'] > latest['MACD_Signal']:
            return f"MACD多头 (MACD: {macd_value:.4f}, 信号线: {signal_value:.4f}, 差值: {macd_diff:.4f}, 柱状图: {histogram:.4f}, 变化: {histogram_change_pct:+.1f}%)"
        else:
            return f"MACD空头 (MACD: {macd_value:.4f}, 信号线: {signal_value:.4f}, 差值: {macd_diff:.4f}, 柱状图: {histogram:.4f}, 变化: {histogram_change_pct:+.1f}%)"
    
    def analyze_volume(self, df):
        """分析成交量"""
        if df is None or len(df) < 20:
            return "数据不足"
            
        latest_volume_ratio = df['Volume_Ratio'].iloc[-1]
        
        if latest_volume_ratio > 1.5:
            return f"成交量放大 ({latest_volume_ratio:.1f}倍)"
        elif latest_volume_ratio < 0.5:
            return f"成交量萎缩 ({latest_volume_ratio:.1f}倍)"
        else:
            return f"成交量正常 ({latest_volume_ratio:.1f}倍)"
    
    def analyze_support_resistance(self, df):
        """分析支撑阻力位"""
        if df is None or len(df) < 20:
            return "数据不足"
            
        latest = df.iloc[-1]
        current_price = latest['Close']
        
        # 枢轴点分析
        pivot = latest['Pivot']
        r1, s1 = latest['R1'], latest['S1']
        r2, s2 = latest['R2'], latest['S2']
        
        # 斐波那契回撤位分析
        fib_23_6 = latest['Fib_23.6']
        fib_38_2 = latest['Fib_38.2']
        fib_50_0 = latest['Fib_50.0']
        fib_61_8 = latest['Fib_61.8']
        fib_78_6 = latest['Fib_78.6']
        
        # 关键支撑阻力位
        resistance_1 = latest['Resistance_1']
        resistance_2 = latest['Resistance_2']
        support_1 = latest['Support_1']
        support_2 = latest['Support_2']
        
        # 分析价格与关键位的关系
        levels_info = []
        
        # 枢轴点分析
        if current_price > r1:
            levels_info.append(f"突破R1({r1:.4f})")
        elif current_price > pivot:
            levels_info.append(f"在枢轴点({pivot:.4f})上方")
        elif current_price > s1:
            levels_info.append(f"在S1({s1:.4f})上方")
        else:
            levels_info.append(f"跌破S1({s1:.4f})")
        
        # 斐波那契分析
        if current_price > fib_23_6:
            levels_info.append(f"斐波那契23.6%({fib_23_6:.4f})上方")
        elif current_price > fib_38_2:
            levels_info.append(f"斐波那契38.2%({fib_38_2:.4f})上方")
        elif current_price > fib_50_0:
            levels_info.append(f"斐波那契50%({fib_50_0:.4f})上方")
        elif current_price > fib_61_8:
            levels_info.append(f"斐波那契61.8%({fib_61_8:.4f})上方")
        else:
            levels_info.append(f"斐波那契78.6%({fib_78_6:.4f})下方")
        
        return f"枢轴点: {pivot:.4f}, R1: {r1:.4f}, S1: {s1:.4f}, 斐波那契50%: {fib_50_0:.4f}, 关键阻力: {resistance_1:.4f}, 关键支撑: {support_1:.4f}"
    
    def analyze_volume_profile_signals(self, df):
        """分析成交量分布信号"""
        if df is None or len(df) < 20:
            return "数据不足"
            
        latest = df.iloc[-1]
        current_price = latest['Close']
        vwap = latest['VWAP']
        poc = latest['POC']
        volume_strength = latest['Volume_Strength']
        
        # VWAP分析
        vwap_diff = ((current_price - vwap) / vwap) * 100
        
        # POC分析
        poc_diff = ((current_price - poc) / poc) * 100
        
        # 成交量强度分析
        if volume_strength > 1.5:
            volume_signal = f"成交量放大({volume_strength:.1f}倍)"
        elif volume_strength < 0.5:
            volume_signal = f"成交量萎缩({volume_strength:.1f}倍)"
        else:
            volume_signal = f"成交量正常({volume_strength:.1f}倍)"
        
        return f"VWAP: {vwap:.4f}({vwap_diff:+.1f}%), POC: {poc:.4f}({poc_diff:+.1f}%), {volume_signal}"
    
    def get_comprehensive_data(self):
        """获取综合数据"""
        print("正在获取关注币种数据...")
        
        # 获取基本信息
        coins_info = self.get_focus_coins_info()
        
        results = []
        
        for coin in coins_info:
            symbol = coin['symbol']
            print(f"正在分析 {symbol}...")
            
            # 获取多时间框架数据（按周->日->4小时->1小时顺序）
            weekly_data = self.get_klines_data(symbol, '1w', 50)  # 周线
            daily_data = self.get_klines_data(symbol, '1d', 100)  # 日线
            h4_data = self.get_klines_data(symbol, '4h', 100)     # 4小时
            h1_data = self.get_klines_data(symbol, '1h', 100)     # 1小时
            
            # 计算指标
            weekly_indicators = self.calculate_indicators(weekly_data)
            daily_indicators = self.calculate_indicators(daily_data)
            h4_indicators = self.calculate_indicators(h4_data)
            h1_indicators = self.calculate_indicators(h1_data)
            
            # 分析信号
            analysis = {
                'symbol': symbol,
                'current_price': coin['price'],
                'change_24h': coin['change_24h'],
                'volume_24h': coin['volume_24h'],
                'rank': coin['rank'],
                
                # 周线分析（宏观趋势）
                'weekly_trend': f"SMA20: {weekly_indicators['SMA20'].iloc[-1]:.4f}" if weekly_indicators is not None else "数据不足",
                'weekly_bb': self.analyze_bollinger_patterns(weekly_indicators),
                'weekly_rsi': self.analyze_rsi_signals(weekly_indicators),
                'weekly_macd': self.analyze_macd_signals(weekly_indicators),
                'weekly_volume': self.analyze_volume(weekly_indicators),
                'weekly_support_resistance': self.analyze_support_resistance(weekly_indicators),
                'weekly_volume_profile': self.analyze_volume_profile_signals(weekly_indicators),
                
                # 日线分析
                'daily_trend': f"SMA20: {daily_indicators['SMA20'].iloc[-1]:.4f}" if daily_indicators is not None else "数据不足",
                'daily_bb': self.analyze_bollinger_patterns(daily_indicators),
                'daily_rsi': self.analyze_rsi_signals(daily_indicators),
                'daily_macd': self.analyze_macd_signals(daily_indicators),
                'daily_volume': self.analyze_volume(daily_indicators),
                'daily_support_resistance': self.analyze_support_resistance(daily_indicators),
                'daily_volume_profile': self.analyze_volume_profile_signals(daily_indicators),
                
                # 4小时分析
                'h4_bb': self.analyze_bollinger_patterns(h4_indicators),
                'h4_rsi': self.analyze_rsi_signals(h4_indicators),
                'h4_macd': self.analyze_macd_signals(h4_indicators),
                'h4_volume': self.analyze_volume(h4_indicators),
                'h4_support_resistance': self.analyze_support_resistance(h4_indicators),
                'h4_volume_profile': self.analyze_volume_profile_signals(h4_indicators),
                
                # 1小时分析
                'h1_bb': self.analyze_bollinger_patterns(h1_indicators),
                'h1_rsi': self.analyze_rsi_signals(h1_indicators),
                'h1_macd': self.analyze_macd_signals(h1_indicators),
                'h1_volume': self.analyze_volume(h1_indicators),
                'h1_support_resistance': self.analyze_support_resistance(h1_indicators),
                'h1_volume_profile': self.analyze_volume_profile_signals(h1_indicators),
            }
            
            results.append(analysis)
            
            # 避免请求过于频繁
            time.sleep(0.1)
        
        return results
    
    def generate_markdown_report(self, results):
        """生成Markdown格式报告"""
        timestamp = datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")
        
        markdown_content = f"""# 虚拟货币技术分析报告

**生成时间**: {timestamp}  
**分析币种**: BTC, ETH, SOL, DOGE, PEPE  
**分析框架**: 周线 → 日线 → 4小时 → 1小时

---

"""
        
        for coin in results:
            symbol_name = coin['symbol'].replace('USDT', '')
            change_color = "🟢" if coin['change_24h'] > 0 else "🔴"
            
            markdown_content += f"""## {symbol_name} ({coin['symbol']})

**当前价格**: ${coin['current_price']:.4f}  
**24h涨跌**: {change_color} {coin['change_24h']:+.2f}%  
**24h成交量**: {coin['volume_24h']:,.0f}

### 📊 周线分析 (宏观趋势)
- **趋势**: {coin['weekly_trend']}
- **布林线**: {coin['weekly_bb']}
- **RSI**: {coin['weekly_rsi']}
- **MACD**: {coin['weekly_macd']}
- **成交量**: {coin['weekly_volume']}
- **支撑阻力**: {coin['weekly_support_resistance']}
- **成交量分布**: {coin['weekly_volume_profile']}

### 📈 日线分析
- **趋势**: {coin['daily_trend']}
- **布林线**: {coin['daily_bb']}
- **RSI**: {coin['daily_rsi']}
- **MACD**: {coin['daily_macd']}
- **成交量**: {coin['daily_volume']}
- **支撑阻力**: {coin['daily_support_resistance']}
- **成交量分布**: {coin['daily_volume_profile']}

### ⚡ 4小时分析
- **布林线**: {coin['h4_bb']}
- **RSI**: {coin['h4_rsi']}
- **MACD**: {coin['h4_macd']}
- **成交量**: {coin['h4_volume']}
- **支撑阻力**: {coin['h4_support_resistance']}
- **成交量分布**: {coin['h4_volume_profile']}

### 🔥 1小时分析
- **布林线**: {coin['h1_bb']}
- **RSI**: {coin['h1_rsi']}
- **MACD**: {coin['h1_macd']}
- **成交量**: {coin['h1_volume']}
- **支撑阻力**: {coin['h1_support_resistance']}
- **成交量分布**: {coin['h1_volume_profile']}

---

"""
        
        return markdown_content
    
    def print_data(self, results):
        """打印数据到控制台"""
        print("\n" + "="*100)
        print("关注币种技术分析数据")
        print("="*100)
        
        for coin in results:
            symbol_name = coin['symbol'].replace('USDT', '')
            change_color = "🟢" if coin['change_24h'] > 0 else "🔴"
            
            print(f"\n【{symbol_name}】 ({coin['symbol']})")
            print(f"当前价格: ${coin['current_price']:.4f} | 24h涨跌: {change_color} {coin['change_24h']:+.2f}% | 24h成交量: {coin['volume_24h']:,.0f}")
            
            print(f"\n📊 周线分析 (宏观趋势):")
            print(f"  趋势: {coin['weekly_trend']}")
            print(f"  布林线: {coin['weekly_bb']}")
            print(f"  RSI: {coin['weekly_rsi']}")
            print(f"  MACD: {coin['weekly_macd']}")
            print(f"  成交量: {coin['weekly_volume']}")
            print(f"  支撑阻力: {coin['weekly_support_resistance']}")
            print(f"  成交量分布: {coin['weekly_volume_profile']}")
            
            print(f"\n📈 日线分析:")
            print(f"  趋势: {coin['daily_trend']}")
            print(f"  布林线: {coin['daily_bb']}")
            print(f"  RSI: {coin['daily_rsi']}")
            print(f"  MACD: {coin['daily_macd']}")
            print(f"  成交量: {coin['daily_volume']}")
            print(f"  支撑阻力: {coin['daily_support_resistance']}")
            print(f"  成交量分布: {coin['daily_volume_profile']}")
            
            print(f"\n⚡ 4小时分析:")
            print(f"  布林线: {coin['h4_bb']}")
            print(f"  RSI: {coin['h4_rsi']}")
            print(f"  MACD: {coin['h4_macd']}")
            print(f"  成交量: {coin['h4_volume']}")
            print(f"  支撑阻力: {coin['h4_support_resistance']}")
            print(f"  成交量分布: {coin['h4_volume_profile']}")
            
            print(f"\n🔥 1小时分析:")
            print(f"  布林线: {coin['h1_bb']}")
            print(f"  RSI: {coin['h1_rsi']}")
            print(f"  MACD: {coin['h1_macd']}")
            print(f"  成交量: {coin['h1_volume']}")
            print(f"  支撑阻力: {coin['h1_support_resistance']}")
            print(f"  成交量分布: {coin['h1_volume_profile']}")
            
            print("-" * 80)
    
    def save_to_markdown(self, results):
        """保存数据到Markdown文件"""
        markdown_content = self.generate_markdown_report(results)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"crypto_analysis_{timestamp}.md"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        print(f"\n📄 Markdown报告已保存到: {filename}")
        return filename

def main():
    fetcher = CryptoDataFetcher()
    
    # 测试API连接
    print("正在测试API连接...")
    if not fetcher.test_api_connection():
        print("API连接失败，请检查您的API密钥是否正确")
        return
    
    # 获取数据
    results = fetcher.get_comprehensive_data()
    fetcher.print_data(results)
    markdown_file = fetcher.save_to_markdown(results)
    
    print(f"\n✅ 分析完成！")
    print(f"📊 分析了 {len(results)} 个币种")
    print(f"📄 报告已保存为: {markdown_file}")
    print(f"💡 您可以在支持Markdown的编辑器中打开查看")

if __name__ == "__main__":
    main()
