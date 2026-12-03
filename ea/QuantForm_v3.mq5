//+------------------------------------------------------------------+
//| QuantForm v3 - HTF sweep into FVG, weighted trend bias           |
//|                 three robots in one EA: 1h, 2h and 4h scale      |
//|                                                                  |
//| Each robot (shorts; longs mirror):                               |
//|  - Unswept swing high on its timeframe (2 lower highs each side) |
//|  - Unfilled bearish FVG on its timeframe or the next one up,     |
//|    starting within 0.5 x ATR above that swing high               |
//|  - Price sweeps the high -> sell limit at the FVG's lower edge   |
//|    (cancelled after the robot's entry window)                    |
//|  Robot 1h: swings H1, FVGs H1+H4, ATR H1, window 4h,  hold 5d     |
//|  Robot 2h: swings H2, FVGs H2+H8, ATR H2, window 8h,  hold 10d    |
//|  Robot 4h: swings H4, FVGs H4+D1, ATR H4, window 16h, hold 20d    |
//| Filters (all robots): weighted daily bias |score| >= 7 in the    |
//|   trade's direction; daily ATR(14) above its 100-day median.     |
//| Exits: stop 1 x ATR, half off at +1R + stop to breakeven,        |
//|   runner to +2R, time stop at the robot's max hold.              |
//| Risk: RiskPercent of equity per trade, cut to 1/2 below -3% and  |
//|   1/4 below -5% from the equity peak (peak shared by all charts).|
//| Guards: no new trades after -2% on the day; none at all once     |
//|   equity is 9% below InitialBalance.                             |
//| v3.01: one order per FVG entry level (no doubled-up entries).    |
//| Attach ONE copy per pair (any chart timeframe). Majors: all      |
//| three robots on. EURJPY / GBPJPY: only Robot4h on.               |
//+------------------------------------------------------------------+
#property copyright "QuantForm"
#property version   "3.01"
#property strict

#include <Trade\Trade.mqh>
CTrade trade;

//--- inputs
input bool   Robot1h               = true;     // run the 1h robot on this pair
input bool   Robot2h               = true;     // run the 2h robot on this pair
input bool   Robot4h               = true;     // run the 4h robot on this pair
input double RiskPercent           = 0.5;      // risk per trade, % of equity (each robot)
input int    BiasThreshold         = 7;        // |bias score| needed (max 10)
input bool   UseVolFilter          = true;     // only trade when daily ATR > its median
input int    ATRPeriod             = 14;
input int    VolMedianDays         = 100;
input double FVGNearATR            = 0.5;      // FVG must start within this x ATR of the swing
input double StopATR               = 1.0;      // stop = this x ATR of the robot's timeframe
input double PartialAtR            = 1.0;      // take half off at this R
input double RunnerR               = 2.0;      // runner target in R
input int    SwingLookbackBars     = 480;      // bars to look back for swings (~20 days at 1h scale)
input int    FVGLookbackBars       = 600;      // bars to scan for FVGs
input int    MaxPositionsPerRobot  = 2;        // per robot, per pair (positions + pending orders)
input double DailyStopPct          = 2.0;      // stop new entries after this % daily equity loss
input double MaxDDStopPct          = 9.0;      // stop new entries if equity falls this % below InitialBalance
input double InitialBalance        = 100000;   // account starting balance
input bool   UseDDThrottle         = true;     // cut risk while the account is in drawdown
input double ThrottleDD1           = 3.0;      // % below equity peak -> half risk
input double ThrottleDD2           = 5.0;      // % below equity peak -> quarter risk
input bool   CloseBeforeWeekend    = false;    // keep false on a Swing account
input int    FridayCloseHour       = 22;       // server hour on Friday to flatten (if enabled)
input long   MagicBase             = 26112025; // robots use MagicBase+1 (=v2 magic, adopts v2 trades), +2, +4

//--- robots
#define NROB 3
ENUM_TIMEFRAMES RTF[NROB]  = {PERIOD_H1, PERIOD_H2, PERIOD_H4};   // swings, ATR
ENUM_TIMEFRAMES RTF2[NROB] = {PERIOD_H4, PERIOD_H8, PERIOD_D1};   // second FVG timeframe
int    RWIN[NROB]  = {240, 480, 960};        // entry window, minutes
int    RHOLD[NROB] = {120, 240, 480};        // max hold, hours
int    RMUL[NROB]  = {1, 2, 4};
string RNAME[NROB] = {"1h", "2h", "4h"};
bool   ron[NROB];
long   rmagic[NROB];
int    rATR[NROB];
datetime rLastBar[NROB];

struct Swing { datetime t; double price; int kind; bool done; int rb; };   // kind 1 = high, -1 = low
Swing  swings[];
struct UsedEdge { int rb; double edge; datetime t; };
UsedEdge used[];                             // FVG entries already traded (one order per entry level)

bool EdgeUsed(int b, double edge)
  {
   double tol = 2 * SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   UsedEdge keep[];
   bool hit = false;
   for(int i = 0; i < ArraySize(used); i++)
     {
      if(TimeCurrent() - used[i].t > (long)RWIN[b] * 60 * 4) continue;      // forget old entries
      int k = ArraySize(keep); ArrayResize(keep, k + 1); keep[k] = used[i];
      if(used[i].rb == b && MathAbs(used[i].edge - edge) <= tol) hit = true;
     }
   ArrayResize(used, ArraySize(keep));
   for(int i = 0; i < ArraySize(keep); i++) used[i] = keep[i];
   return hit;
  }

void MarkEdge(int b, double edge)
  {
   int k = ArraySize(used); ArrayResize(used, k + 1);
   used[k].rb = b; used[k].edge = edge; used[k].t = TimeCurrent();
  }
int    hATR_D1 = INVALID_HANDLE;
datetime dayKey = 0;
double dayStartEquity = 0;
bool   haltedForDay = false, haltedForGood = false;

//+------------------------------------------------------------------+
int OnInit()
  {
   ron[0] = Robot1h; ron[1] = Robot2h; ron[2] = Robot4h;
   hATR_D1 = iATR(_Symbol, PERIOD_D1, ATRPeriod);
   if(hATR_D1 == INVALID_HANDLE) { Print("Daily ATR handle failed"); return INIT_FAILED; }
   for(int b = 0; b < NROB; b++)
     {
      rmagic[b] = MagicBase + RMUL[b];
      rATR[b] = INVALID_HANDLE;
      rLastBar[b] = 0;
      if(!ron[b]) continue;
      rATR[b] = iATR(_Symbol, RTF[b], ATRPeriod);
      if(rATR[b] == INVALID_HANDLE) { Print("ATR handle failed for robot ", RNAME[b]); return INIT_FAILED; }
     }
   dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
   dayKey = iTime(_Symbol, PERIOD_D1, 0);
   for(int b = 0; b < NROB; b++) if(ron[b]) RefreshSwings(b);
   PrintFormat("QuantForm v3 on %s: 1h=%s 2h=%s 4h=%s risk=%.2f%%", _Symbol,
               Robot1h ? "on" : "off", Robot2h ? "on" : "off", Robot4h ? "on" : "off", RiskPercent);
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   if(hATR_D1 != INVALID_HANDLE) IndicatorRelease(hATR_D1);
   for(int b = 0; b < NROB; b++) if(rATR[b] != INVALID_HANDLE) IndicatorRelease(rATR[b]);
  }

//+------------------------------------------------------------------+
double Buf(int handle, int shift)
  {
   double v[];
   if(CopyBuffer(handle, 0, shift, 1, v) != 1) return 0.0;
   return v[0];
  }

int Sgn(double x) { return (x > 0) ? 1 : ((x < 0) ? -1 : 0); }

int RobotOfMagic(long m)
  {
   for(int b = 0; b < NROB; b++) if(rmagic[b] == m) return b;
   return -1;
  }

//--- weighted trend bias from daily closes before today
int BiasScore()
  {
   double c[];
   ArraySetAsSeries(c, true);
   if(CopyClose(_Symbol, PERIOD_D1, 0, 62, c) < 62) return 0;
   double last = c[1];
   return 4 * Sgn(last - c[61]) + 3 * Sgn(last - c[21]) + 2 * Sgn(last - c[6]) + Sgn(last - c[2]);
  }

//--- daily ATR of yesterday above its median over the last VolMedianDays days
bool HighVol()
  {
   if(!UseVolFilter) return true;
   double a[];
   if(CopyBuffer(hATR_D1, 0, 1, VolMedianDays, a) < VolMedianDays) return false;
   ArraySetAsSeries(a, true);
   double y = a[0];
   ArraySort(a);
   double med = (VolMedianDays % 2 == 1) ? a[VolMedianDays / 2]
                : 0.5 * (a[VolMedianDays / 2 - 1] + a[VolMedianDays / 2]);
   return y > med;
  }

//--- rebuild robot b's list of unswept swing points (called on each new bar of its timeframe)
void RefreshSwings(int b)
  {
   MqlRates r[];
   ArraySetAsSeries(r, true);
   int n = CopyRates(_Symbol, RTF[b], 0, SwingLookbackBars + 5, r);
   if(n < 10) return;
   datetime oldest = r[n - 3].time;
   Swing keep[];
   for(int i = 0; i < ArraySize(swings); i++)
     {
      bool mine = (swings[i].rb == b);
      if(mine && (swings[i].done || swings[i].t < oldest)) continue;   // drop finished / too old
      int k = ArraySize(keep); ArrayResize(keep, k + 1); keep[k] = swings[i];
     }
   ArrayResize(swings, ArraySize(keep));
   for(int i = 0; i < ArraySize(keep); i++) swings[i] = keep[i];
   for(int s = 3; s < n - 2; s++)            // a swing needs two completed bars after it
     {
      bool isHigh = r[s].high >= r[s - 1].high && r[s].high >= r[s - 2].high &&
                    r[s].high >= r[s + 1].high && r[s].high >= r[s + 2].high;
      bool isLow  = r[s].low <= r[s - 1].low && r[s].low <= r[s - 2].low &&
                    r[s].low <= r[s + 1].low && r[s].low <= r[s + 2].low;
      if(isHigh) AddSwing(r, s, 1, b);
      if(isLow)  AddSwing(r, s, -1, b);
     }
  }

void AddSwing(MqlRates &r[], int s, int kind, int b)
  {
   for(int i = 0; i < ArraySize(swings); i++)
      if(swings[i].rb == b && swings[i].t == r[s].time && swings[i].kind == kind) return;
   double level = (kind == 1) ? r[s].high : r[s].low;
   for(int j = s - 1; j >= 0; j--)          // already swept since it formed? not liquidity any more
     {
      if(kind == 1 && r[j].high > level) return;
      if(kind == -1 && r[j].low < level) return;
     }
   int k = ArraySize(swings);
   ArrayResize(swings, k + 1);
   swings[k].t = r[s].time; swings[k].price = level; swings[k].kind = kind; swings[k].done = false; swings[k].rb = b;
  }

//--- nearest unfilled opposing FVG edge just beyond the swept level; 0 if none
double FindEdge(int b, int kind, double level, double nearDist)
  {
   double best = 0.0;
   ENUM_TIMEFRAMES tfs[2];
   tfs[0] = RTF[b]; tfs[1] = RTF2[b];
   for(int t = 0; t < 2; t++)
     {
      MqlRates r[];
      ArraySetAsSeries(r, true);
      int n = CopyRates(_Symbol, tfs[t], 0, FVGLookbackBars, r);
      for(int k = 1; k < n - 2; k++)         // k = newest candle of the 3-candle pattern
        {
         if(kind == 1 && r[k].high < r[k + 2].low)          // bearish FVG above a swing high
           {
            double lo = r[k].high, hi = r[k + 2].low;
            if(lo < level || lo > level + nearDist) continue;
            bool filled = false;
            for(int j = k - 1; j >= 1; j--) if(r[j].high >= hi) { filled = true; break; }
            if(filled) continue;
            if(best == 0.0 || lo < best) best = lo;
           }
         if(kind == -1 && r[k].low > r[k + 2].high)         // bullish FVG below a swing low
           {
            double lo = r[k + 2].high, hi = r[k].low;
            if(hi > level || hi < level - nearDist) continue;
            bool filled = false;
            for(int j = k - 1; j >= 1; j--) if(r[j].low <= lo) { filled = true; break; }
            if(filled) continue;
            if(best == 0.0 || hi > best) best = hi;
           }
        }
     }
   return best;
  }

//--- drawdown throttle: peak equity stored in a terminal global so all charts and robots share it
double RiskScale()
  {
   if(!UseDDThrottle) return 1.0;
   string key = "QF_PEAK_" + IntegerToString(AccountInfoInteger(ACCOUNT_LOGIN));
   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   double peak = GlobalVariableCheck(key) ? GlobalVariableGet(key) : MathMax(eq, InitialBalance);
   if(eq > peak) peak = eq;
   GlobalVariableSet(key, peak);
   double dd = (peak - eq) / peak * 100.0;
   if(dd >= ThrottleDD2) return 0.25;
   if(dd >= ThrottleDD1) return 0.5;
   return 1.0;
  }

double LotsForRisk(double stopDist)
  {
   double riskMoney = AccountInfoDouble(ACCOUNT_EQUITY) * RiskPercent / 100.0 * RiskScale();
   double tickVal  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tickSize = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   if(tickVal <= 0 || tickSize <= 0 || stopDist <= 0) return 0.0;
   double lots = riskMoney / (stopDist / tickSize * tickVal);
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double vmin = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double vmax = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   lots = MathFloor(lots / step) * step;
   if(lots < vmin) return 0.0;
   return MathMin(lots, vmax);
  }

int CountRobot(int b)
  {
   int c = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(tk > 0 && PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == rmagic[b]) c++;
     }
   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      ulong tk = OrderGetTicket(i);
      if(tk > 0 && OrderGetString(ORDER_SYMBOL) == _Symbol && OrderGetInteger(ORDER_MAGIC) == rmagic[b]) c++;
     }
   return c;
  }

//--- cancel this EA's pending orders (all, or only those past their robot's entry window)
void DeleteMyOrders(bool onlyExpired)
  {
   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      ulong tk = OrderGetTicket(i);
      if(tk == 0 || OrderGetString(ORDER_SYMBOL) != _Symbol) continue;
      int b = RobotOfMagic(OrderGetInteger(ORDER_MAGIC));
      if(b < 0) continue;
      datetime setup = (datetime)OrderGetInteger(ORDER_TIME_SETUP);
      if(!onlyExpired || TimeCurrent() - setup > RWIN[b] * 60) trade.OrderDelete(tk);
     }
  }

//--- partial at +1R, breakeven, time stop, optional weekend flatten
void ManagePositions()
  {
   MqlDateTime now; TimeToStruct(TimeCurrent(), now);
   bool flatten = CloseBeforeWeekend && now.day_of_week == 5 && now.hour >= FridayCloseHour;
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double vmin = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double pt   = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(tk == 0 || PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      int b = RobotOfMagic(PositionGetInteger(POSITION_MAGIC));
      if(b < 0) continue;
      long   type  = PositionGetInteger(POSITION_TYPE);
      double open  = PositionGetDouble(POSITION_PRICE_OPEN);
      double sl    = PositionGetDouble(POSITION_SL);
      double tp    = PositionGetDouble(POSITION_TP);
      double vol   = PositionGetDouble(POSITION_VOLUME);
      datetime opened = (datetime)PositionGetInteger(POSITION_TIME);
      if(flatten || TimeCurrent() - opened > (long)RHOLD[b] * 3600) { trade.PositionClose(tk); continue; }
      double R = MathAbs(open - sl);
      bool atBE = (MathAbs(sl - open) <= 2 * pt);
      if(atBE || R <= 0) continue;                        // partial already taken
      double price = (type == POSITION_TYPE_BUY) ? SymbolInfoDouble(_Symbol, SYMBOL_BID)
                                                 : SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      double gain = (type == POSITION_TYPE_BUY) ? price - open : open - price;
      if(gain >= PartialAtR * R)
        {
         double half = MathFloor((vol / 2.0) / step) * step;
         if(half >= vmin && vol - half >= vmin) trade.PositionClosePartial(tk, half);
         trade.PositionModify(tk, open, tp);              // stop to breakeven on the runner
        }
     }
  }

//--- guards for prop-firm limits
void UpdateGuards()
  {
   datetime d = iTime(_Symbol, PERIOD_D1, 0);
   if(d != dayKey) { dayKey = d; dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY); haltedForDay = false; }
   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   if(!haltedForDay && eq <= dayStartEquity * (1.0 - DailyStopPct / 100.0))
     { haltedForDay = true; DeleteMyOrders(false); Print("Daily loss guard hit - no new trades today"); }
   if(!haltedForGood && eq <= InitialBalance * (1.0 - MaxDDStopPct / 100.0))
     { haltedForGood = true; DeleteMyOrders(false); Print("Max drawdown guard hit - EA stopped opening trades"); }
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   UpdateGuards();
   ManagePositions();
   DeleteMyOrders(true);                                   // cancel limits older than their entry window

   for(int b = 0; b < NROB; b++)
     {
      if(!ron[b]) continue;
      datetime bt = iTime(_Symbol, RTF[b], 0);
      if(bt != rLastBar[b]) { rLastBar[b] = bt; RefreshSwings(b); }
     }

   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   int bias = -999;                                        // computed once, only if a sweep happens
   for(int i = 0; i < ArraySize(swings); i++)
     {
      if(swings[i].done) continue;
      int b = swings[i].rb;
      if(b < 0 || b >= NROB || !ron[b]) continue;
      int kind = swings[i].kind;
      double level = swings[i].price;
      bool swept = (kind == 1) ? bid > level : bid < level;
      if(!swept) continue;
      swings[i].done = true;                                // each swing is used once
      if(haltedForDay || haltedForGood) continue;
      if(CountRobot(b) >= MaxPositionsPerRobot) continue;

      int side = -kind;                                     // sweep of a high -> short, of a low -> long
      if(bias == -999) bias = BiasScore();
      if(side * bias < BiasThreshold) continue;
      if(!HighVol()) continue;

      double atr = Buf(rATR[b], 1);
      if(atr <= 0) continue;
      double edge = FindEdge(b, kind, level, FVGNearATR * atr);
      if(edge == 0.0) continue;

      double stopDist = StopATR * atr;
      double lots = LotsForRisk(stopDist);
      if(lots <= 0) continue;
      int dg = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
      edge = NormalizeDouble(edge, dg);
      if(EdgeUsed(b, edge)) continue;                       // two swings swept at once -> one order only
      MarkEdge(b, edge);
      string cmt = "QF3-" + RNAME[b];
      trade.SetExpertMagicNumber(rmagic[b]);
      if(side == -1)
        {
         double sl = NormalizeDouble(edge + stopDist, dg), tp = NormalizeDouble(edge - RunnerR * stopDist, dg);
         if(bid >= edge) trade.Sell(lots, _Symbol, 0, NormalizeDouble(bid + stopDist, dg), NormalizeDouble(bid - RunnerR * stopDist, dg), cmt);
         else            trade.SellLimit(lots, edge, _Symbol, sl, tp, ORDER_TIME_GTC, 0, cmt);
        }
      else
        {
         double sl = NormalizeDouble(edge - stopDist, dg), tp = NormalizeDouble(edge + RunnerR * stopDist, dg);
         if(ask <= edge) trade.Buy(lots, _Symbol, 0, NormalizeDouble(ask - stopDist, dg), NormalizeDouble(ask + RunnerR * stopDist, dg), cmt);
         else            trade.BuyLimit(lots, edge, _Symbol, sl, tp, ORDER_TIME_GTC, 0, cmt);
        }
      PrintFormat("QF3 %s robot %s %s level=%.5f edge=%.5f stop=%.5f lots=%.2f bias=%d",
                  _Symbol, RNAME[b], side == 1 ? "LONG" : "SHORT", level, edge, stopDist, lots, bias);
     }
  }
//+------------------------------------------------------------------+
