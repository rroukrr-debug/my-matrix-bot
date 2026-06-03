from ctrader.api import *
import pandas as pd
import numpy as np
from datetime import datetime

class V3InstitutionalScoringBot(Bot):

    def on_start(self):
        # ==========================================
        # --- إعدادات نظام التداول V3 ---
        # ==========================================
        self.SYMBOL_NAME = "NAS100"             # الرمز المراد تداوله (تأكد من مطابقتها في cTrader)
        self.LOT_SIZE = 0.01                    # حجم اللوت/الوحدات لكل أمر منفرد
        self.LABEL = "V3_Momentum_202699"       # معرف خاص بالبوت (بديل الـ Magic Number في cTrader)

        # --- إعدادات إدارة المخاطر والخروج الذكي ---
        self.STOP_LOSS_POINTS = 300            # الـ Stop Loss الأولي بالنقاط
        self.PARTIAL_TP_POINTS = 150           # هدف الصفقات الأولى (جني أرباح جزئي)
        self.BE_TRIGGER_POINTS = 200           # نقاط الربح المطلوبة لتفعيل الـ Break-Even
        self.TRAILING_START_POINTS = 250       # متى يبدأ الحارس الديناميكي (Trailing)
        self.TRAILING_STEP_POINTS = 50         # خطوة الملاحقة الديناميكية

        # --- إعدادات الفلاتر الصارمة ---
        self.ATR_PERIOD = 14
        self.ATR_THRESHOLD = 15.0
        self.EMA_FAST = 20
        self.EMA_SLOW = 50
        self.MAX_SPREAD = 40
        self.START_HOUR = 14
        self.END_HOUR = 21
        
        print("⚡ تم تفعيل نظام V3 الخارق على حساب cTrader...")
        print("🛡️ فلاتر السيولة، نظام حظر الفخاخ، ومحرك الخروج التلقائي الحركي يعمل بكفاءة.")

    def on_bar(self):
        # فحص إذا كانت هناك صفقات مفتوحة تابعة لهذا البوت لتفادي التكرار
        bot_positions = [p for p in self.positions if p.label == self.LABEL]
        if len(bot_positions) > 0:
            return
            
        # فحص الشروط الفنية وسياق السوق مع إغلاق كل شمعة
        res = self.analyze_market_context()
        if res is None:
            return
            
        score, is_buy, is_sell = res
        
        if score >= 5:
            orders_to_open = 2 if (5 <= score <= 7) else 4
            
            if is_buy:
                self.open_structured_positions(TradeType.Buy, orders_to_open)
            elif is_sell:
                self.open_structured_positions(TradeType.Sell, orders_to_open)

    def on_tick(self):
        # تشغيل محرك الخروج الذكي باستمرار مع كل تيك لتأمين الأرباح لحظياً
        self.manage_active_exits()

    # ==========================================
    # --- دالة التحليل المتقدم وسياق السوق ---
    # ==========================================
    def analyze_market_context(self):
        if len(self.bars) < 150:
            return None

        # جلب آخر 150 شمعة وبناء الـ DataFrame الخاص بـ cTrader
        data = {
            'open': [self.bars[i].open for i in range(-150, 0)],
            'high': [self.bars[i].high for i in range(-150, 0)],
            'low': [self.bars[i].low for i in range(-150, 0)],
            'close': [self.bars[i].close for i in range(-150, 0)],
            'tick_volume': [self.bars[i].tick_volume for i in range(-150, 0)]
        }
        df = pd.DataFrame(data)
        
        # 1. حساب الـ True ATR بطريقة Wilder الأصلية
        df['high_low'] = df['high'] - df['low']
        df['high_prevclose'] = np.abs(df['high'] - df['close'].shift(1))
        df['low_prevclose'] = np.abs(df['low'] - df['close'].shift(1))
        df['tr'] = df[['high_low', 'high_prevclose', 'low_prevclose']].max(axis=1)
        df['atr'] = df['tr'].ewm(alpha=1/self.ATR_PERIOD, adjust=False).mean()
        
        # 2. حساب المؤشرات القياسية
        df['ema_fast'] = df['close'].ewm(span=self.EMA_FAST, adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=self.EMA_SLOW, adjust=False).mean()
        
        # 3. حساب الـ ADX بدقة
        df['up_move'] = df['high'] - df['high'].shift(1)
        df['down_move'] = df['low'].shift(1) - df['low']
        df['plus_dm'] = np.where((df['up_move'] > df['down_move']) & (df['up_move'] > 0), df['up_move'], 0.0)
        df['minus_dm'] = np.where((df['down_move'] > df['up_move']) & (df['down_move'] > 0), df['down_move'], 0.0)
        df['plus_di'] = 100 * (df['plus_dm'].ewm(alpha=1/14, adjust=False).mean() / df['atr'])
        df['minus_di'] = 100 * (df['minus_dm'].ewm(alpha=1/14, adjust=False).mean() / df['atr'])
        df['dx'] = 100 * (np.abs(df['plus_di'] - df['minus_di']) / (df['plus_di'] + df['minus_di'] + 1e-10))
        df['adx'] = df['dx'].ewm(alpha=1/14, adjust=False).mean()
        
        df.dropna(inplace=True)
        
        c1 = df.iloc[-2]  # الشمعة المغلقة الأخيرة
        c2 = df.iloc[-3]
        c3 = df.iloc[-4]
        
        # الفلتر الأول: إلغاء التداول تماماً إذا كان الـ ADX ضعيف (منع الـ Range الـقاتل)
        if c1['adx'] < 22:
            return 0, False, False
            
        score = 0
        
        # [وزن ديناميكي]: سياق النقاط يتغير حسب قوة الترند
        adx_trending = c1['adx'] > c2['adx']
        weight_multiplier = 1.5 if adx_trending else 1.0
        
        # 1. فلتر قوة الحركة ATR
        if c1['atr'] >= self.ATR_THRESHOLD:
            score += int(2 * weight_multiplier)
            
        # 2. فلتر التسارع 
        body1 = abs(c1['close'] - c1['open'])
        body2 = abs(c2['close'] - c2['open'])
        body3 = abs(c3['close'] - c3['open'])
        if body1 > body2 and body2 > body3:
            score += 2
            
        # 3. فلتر الحجم السياقي
        avg_volume = (c2['tick_volume'] + c3['tick_volume']) / 2
        if c1['tick_volume'] > (avg_volume * 1.3):
            score += int(2 * weight_multiplier)
            
        # 4. فلتر السبريد في cTrader
        point = self.symbol.tick_size
        current_spread_points = self.symbol.spread / point
        if current_spread_points > self.MAX_SPREAD:
            return 0, False, False
        score += 1
        
        # 5. فلتر توقيت السيولة
        broker_time = self.server_time
        if self.START_HOUR <= broker_time.hour <= self.END_HOUR:
            score += 1
            
        # 6. كسر الهيكل + فلتر فخاخ السيولة (Liquidity Trap Filter)
        is_buy = False
        is_sell = False
        
        recent_high = df.iloc[-7:-2]['high'].max()
        recent_low = df.iloc[-7:-2]['low'].min()
        
        upper_wick = c1['high'] - max(c1['open'], c1['close'])
        lower_wick = min(c1['open'], c1['close']) - c1['low']
        candle_body = abs(c1['close'] - c1['open'])
        
        if c1['ema_fast'] > c1['ema_slow'] and c1['close'] > recent_high:
            if upper_wick < (candle_body * 0.4):
                score += 2
                is_buy = True
            else:
                print("⚠️ cTrader Alert: تم رصد فخ سيولة صاعد (Rejection)! حظر الشراء.")
        elif c1['ema_fast'] < c1['ema_slow'] and c1['close'] < recent_low:
            if lower_wick < (candle_body * 0.4):
                score += 2
                is_sell = True
            else:
                print("⚠️ cTrader Alert: تم رصد فخ سيولة هابط (Stop Hunt)! حظر البيع.")
                
        return score, is_buy, is_sell

    # ==========================================
    # --- دالة فتح وإدارة الأوامر المقسمة يدوياً ---
    # ==========================================
    def open_structured_positions(self, trade_type, num_orders):
        point = self.symbol.tick_size
        price = self.symbol.ask if trade_type == TradeType.Buy else self.symbol.bid
        
        # حساب الـ SL المطلق لحماية الحساب
        base_sl = price - (self.STOP_LOSS_POINTS * point) if trade_type == TradeType.Buy else price + (self.STOP_LOSS_POINTS * point)
        
        print(f"💼 [cTrader Scale-Out]: فتح {num_orders} صفقات مقسمة لحماية رأس المال...")
        
        for i in range(num_orders):
            # النصف الأول من الصفقات نضع له هدف ربح قريب ثابت (Partial TP)
            # النصف الثاني نتركه بدون هدف (Runner) لتتكفل به دالة الـ Trailing Stop الديناميكية
            if i < (num_orders // 2):
                trade_tp = price + (self.PARTIAL_TP_POINTS * point) if trade_type == TradeType.Buy else price - (self.PARTIAL_TP_POINTS * point)
            else:
                trade_tp = None
                
            # تنفيذ الأمر مباشرة داخل الـ API الخاص بـ cTrader
            self.execute_market_order(
                trade_type, 
                self.symbol.name, 
                self.LOT_SIZE, 
                self.LABEL, 
                self.STOP_LOSS_POINTS, 
                self.PARTIAL_TP_POINTS if trade_tp else None
            )

    # ==========================================
    # --- محرك الخروج الذكي (Break-Even & Trailing Engine) ---
    # ==========================================
    def manage_active_exits(self):
        bot_positions = [p for p in self.positions if p.label == self.LABEL]
        if not bot_positions: 
            return
            
        point = self.symbol.tick_size
        current_bid = self.symbol.bid
        current_ask = self.symbol.ask
        
        for p in bot_positions:
            open_price = p.entry_price
            current_sl = p.stop_loss
            
            # --- إدارة صفقات الشراء (BUY) ---
            if p.trade_type == TradeType.Buy:
                profit_points = (current_bid - open_price) / point
                
                # 1. تفعيل الـ Break-Even لحجز منطقة الدخول
                if profit_points >= self.BE_TRIGGER_POINTS and (current_sl is None or current_sl < open_price):
                    new_sl = open_price + (15 * point)
                    self.modify_position(p, new_sl, p.take_profit)
                    print(f"🛡️ [Break-Even]: تم تأمين الصفقة رقم {p.id} عند نقطة الدخول.")
                    
                # 2. ملاحقة الأرباح الديناميكية (Trailing Stop) للـ Runners فقط
                if p.take_profit is None:
                    if current_sl is not None and (current_bid - current_sl) > (self.TRAILING_START_POINTS * point):
                        new_sl = current_bid - (self.TRAILING_STEP_POINTS * point)
                        if new_sl > (current_sl + (10 * point)):
                            self.modify_position(p, new_sl, p.take_profit)
                            
            # --- إدارة صفقات البيع (SELL) ---
            elif p.trade_type == TradeType.Sell:
                profit_points = (open_price - current_ask) / point
                
                # 1. تفعيل الـ Break-Even
                if profit_points >= self.BE_TRIGGER_POINTS and (current_sl is None or current_sl > open_price):
                    new_sl = open_price - (15 * point)
                    self.modify_position(p, new_sl, p.take_profit)
                    print(f"🛡️ [Break-Even]: تم تأمين الصفقة رقم {p.id} عند نقطة الدخول.")
                    
                # 2. ملاحقة الأرباح الديناميكية للـ Runners
                if p.take_profit is None:
                    if current_sl is not None and (current_sl - current_ask) > (self.TRAILING_START_POINTS * point):
                        new_sl = current_ask + (self.TRAILING_STEP_POINTS * point)
                        if current_sl is None or new_sl < (current_sl - (10 * point)):
                            self.modify_position(p, new_sl, p.take_profit)
