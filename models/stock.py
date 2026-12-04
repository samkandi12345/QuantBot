class Stock:

    def __init__(self, symbol, data):
        self.symbol = symbol
        self.data = data

        self.score = 0
        self.normalized_score = 0
        self.grade = ""

        self.indicators = {}
        self.reasons = []

        # Optional fundamentals (P/E, market cap, EPS, margins, D/E).
        # None/empty unless config.settings.FETCH_FUNDAMENTALS is True -
        # see scanner/stock_scanner.py. Always check with .get() and a
        # None fallback; coverage varies a lot by ticker.
        self.fundamentals = {}

    def get_fundamental(self, key):
        return self.fundamentals.get(key)

    def add_indicator(self, name, value):
        self.indicators[name] = value

    def get_indicator(self, name):
        return self.indicators.get(name)
    
    def set_data(self, data):
        self.data = data

    def get_data(self):
        return self.data