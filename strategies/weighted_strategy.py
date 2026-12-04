from strategies.strategy import Strategy
from strategies.weights import *
from config.settings import *


class WeightedStrategy(Strategy):

    @property
    def description(self):
        return (
            "Combines trend, momentum, volatility, and volume "
            "indicators using a weighted scoring model."
        )

    @property
    def max_score(self):
        total = (
            SMA_WEIGHT
            + EMA_WEIGHT
            + RSI_WEIGHT
            + MACD_WEIGHT
            + BOLLINGER_WEIGHT
            + VOLUME_WEIGHT
            + RS_WEIGHT
            + TREND_CONFIRMATION_BONUS
            + MOMENTUM_CONFIRMATION_BONUS
            + VOLUME_CONFIRMATION_BONUS
            + 5  # MACD above zero bonus
        )
        # Only counted when fundamentals are actually being fetched, so
        # leaving FETCH_FUNDAMENTALS off (the default) is 100%
        # behavior-identical to before fundamentals existed.
        if FETCH_FUNDAMENTALS:
            total += FUNDAMENTALS_WEIGHT
        return total

    def score(self, stock, market):

        score = 0
        stock.reasons.clear()

        close = stock.data["Close"].iloc[-1]

        sma = stock.get_indicator(f"SMA_{SMA_PERIOD}").iloc[-1]
        ema = stock.get_indicator(f"EMA_{EMA_PERIOD}").iloc[-1]
        rsi = stock.get_indicator(f"RSI_{RSI_PERIOD}").iloc[-1]

        macd_data = stock.get_indicator(
            f"MACD_{MACD_SHORT_PERIOD}_{MACD_LONG_PERIOD}_{MACD_SIGNAL_PERIOD}"
        )

        macd = macd_data["macd"].iloc[-1]
        signal = macd_data["signal"].iloc[-1]

        # ---------------- SMA ---------------- #

        sma_gap=((close-sma)/sma)*100
        if sma_gap>1.5:
            pts=SMA_WEIGHT
        elif sma_gap>0.75:
            pts=int(SMA_WEIGHT*0.75)
        elif sma_gap>0.25:
            pts=int(SMA_WEIGHT*0.5)
        elif sma_gap>0:
            pts=int(SMA_WEIGHT*0.25)
        else:
            pts=0
        score+=pts
        stock.reasons.append(f"SMA trend (+{pts})")

        # ---------------- EMA ---------------- #

        ema_gap=((close-ema)/ema)*100
        if ema_gap>1.5:
            pts=EMA_WEIGHT
        elif ema_gap>0.75:
            pts=int(EMA_WEIGHT*0.75)
        elif ema_gap>0.25:
            pts=int(EMA_WEIGHT*0.5)
        elif ema_gap>0:
            pts=int(EMA_WEIGHT*0.25)
        else:
            pts=0
        score+=pts
        stock.reasons.append(f"EMA trend (+{pts})")

        # ---------------- RSI ---------------- #

        if rsi < 30:
            score += RSI_WEIGHT
            stock.reasons.append(f"RSI oversold (+{RSI_WEIGHT})")

        elif 30 <= rsi < 40:
            points = int(RSI_WEIGHT * 0.60)
            score += points
            stock.reasons.append(f"RSI weak zone (+{points})")

        elif 40 <= rsi <= 55:
            points = int(RSI_WEIGHT * 0.25)
            score += points
            stock.reasons.append(f"RSI neutral (+{points})")

        elif 55 < rsi <= 70:
            points = int(RSI_WEIGHT * 0.10)
            score += points
            stock.reasons.append(f"RSI slightly high (+{points})")

        else:
            score -= OVERBOUGHT_RSI_PENALTY
            stock.reasons.append(
                f"RSI overbought (-{OVERBOUGHT_RSI_PENALTY})"
            )

        # ---------------- MACD ---------------- #

        if macd > signal:
            score += MACD_WEIGHT
            stock.reasons.append(f"MACD bullish (+{MACD_WEIGHT})")

            if macd > 0:
                score += 5
                stock.reasons.append("MACD above zero (+5)")

        else:
            stock.reasons.append("MACD bearish (+0)")

        # ---------------- BOLLINGER ---------------- #

        bb = stock.get_indicator(
            f"BOLLINGER_{BOLLINGER_PERIOD}_{BOLLINGER_STD_DEV}"
        )

        upper = bb["upper"].iloc[-1]
        middle = bb["middle"].iloc[-1]
        lower = bb["lower"].iloc[-1]

        if close <= lower:
            score += BOLLINGER_WEIGHT
            stock.reasons.append(
                f"Bollinger oversold (+{BOLLINGER_WEIGHT})"
            )

        elif close >= upper:
            stock.reasons.append("Bollinger overextended (+0)")

        elif close < middle:
            points = int(BOLLINGER_WEIGHT * 0.75)
            score += points
            stock.reasons.append(f"Below middle band (+{points})")

        else:
            points = int(BOLLINGER_WEIGHT * 0.40)
            score += points
            stock.reasons.append(f"Above middle band (+{points})")

        # ---------------- VOLUME ---------------- #

        volume = stock.get_indicator(f"VOLUME_{VOLUME_PERIOD}")
        ratio = volume["ratio"].iloc[-1]

        if ratio >= 2:
            score += VOLUME_WEIGHT
            stock.reasons.append(f"Volume surge (+{VOLUME_WEIGHT})")

        elif ratio >= 1.5:
            points = int(VOLUME_WEIGHT * 0.70)
            score += points
            stock.reasons.append(f"Strong volume (+{points})")

        elif ratio >= 1:
            points = int(VOLUME_WEIGHT * 0.40)
            score += points
            stock.reasons.append(f"Above average volume (+{points})")

        else:
            stock.reasons.append("Low volume (+0)")

        # ---------------- RELATIVE STRENGTH ---------------- #

        rs_data = stock.get_indicator("RELATIVE_STRENGTH")

        if rs_data is not None and len(rs_data) > 0:

            rs = rs_data["relative_strength"].iloc[-1]

            if rs == rs:

                if rs >= 1.10:
                    score += RS_WEIGHT
                    stock.reasons.append(
                        f"Strongly outperforming index (+{RS_WEIGHT})"
                    )

                elif rs >= 1.0:
                    points = int(RS_WEIGHT * 0.50)
                    score += points
                    stock.reasons.append(
                        f"Outperforming index (+{points})"
                    )

                else:
                    score -= WEAK_RS_PENALTY
                    stock.reasons.append(
                        f"Underperforming index (-{WEAK_RS_PENALTY})"
                    )

        # ---------------- CONFIRMATION BONUSES ---------------- #

        if close > sma and close > ema:
            score += TREND_CONFIRMATION_BONUS
            stock.reasons.append(
                f"Trend confirmed (+{TREND_CONFIRMATION_BONUS})"
            )

        if macd > signal and 40 <= rsi <= 60:
            score += MOMENTUM_CONFIRMATION_BONUS
            stock.reasons.append(
                f"Momentum confirmed (+{MOMENTUM_CONFIRMATION_BONUS})"
            )

        if ratio >= 1.5 and close > ema:
            score += VOLUME_CONFIRMATION_BONUS
            stock.reasons.append(
                f"Volume confirms trend (+{VOLUME_CONFIRMATION_BONUS})"
            )

        # ---------------- FUNDAMENTALS (opt-in) ---------------- #
        # No-op unless config.settings.FETCH_FUNDAMENTALS is True. Even
        # when on, a stock with missing fundamentals fields (common -
        # coverage varies a lot by ticker) simply scores 0 points here
        # rather than being penalized - absence of data isn't evidence
        # of bad fundamentals.
        if FETCH_FUNDAMENTALS:
            score += self._fundamentals_score(stock)

        stock.score = score

        return self.finalize(stock)

    def _fundamentals_score(self, stock):
        """
        Splits FUNDAMENTALS_WEIGHT between valuation (P/E) and quality
        (profit margin) - two fields with relatively good Yahoo Finance
        coverage (debt/equity and free cashflow are recorded but not
        scored because coverage is less reliable). Any
        missing field scores 0 for its half rather than being penalized.
        """
        half = FUNDAMENTALS_WEIGHT / 2
        points = 0

        pe = stock.get_fundamental("pe_ratio")
        if pe is not None and pe > 0:
            if pe <= PE_RATIO_GOOD_MAX:
                pts = half
            elif pe <= PE_RATIO_ACCEPTABLE_MAX:
                pts = half * 0.5
            else:
                pts = 0
            if pts:
                points += pts
                stock.reasons.append(f"P/E {pe:.1f} (+{pts:.1f})")

        margin = stock.get_fundamental("profit_margin")
        if margin is not None:
            if margin >= PROFIT_MARGIN_GOOD_MIN:
                pts = half
            elif margin >= PROFIT_MARGIN_ACCEPTABLE_MIN:
                pts = half * 0.5
            else:
                pts = 0
            if pts:
                points += pts
                stock.reasons.append(f"Profit margin {margin:.1%} (+{pts:.1f})")

        return points
