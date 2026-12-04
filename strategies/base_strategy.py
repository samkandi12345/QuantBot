from abc import ABC, abstractmethod


class BaseStrategy(ABC):

    @abstractmethod
    def score(self, stock):
        """
        Analyze a stock and populate:

        - score
        - normalized_score
        - grade
        - reasons

        Returns the updated stock.
        """
        pass