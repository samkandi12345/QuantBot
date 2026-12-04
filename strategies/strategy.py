from abc import ABC, abstractmethod


class Strategy(ABC):

    @property
    def name(self):
        return self.__class__.__name__

    @property
    def description(self):
        return self.name

    @property
    def version(self):
        return "1.0"

    @property
    def identifier(self):
        return f"{self.name}-v{self.version}"

    @property
    @abstractmethod
    def max_score(self):
        """
        Maximum score this strategy can produce.
        """
        raise NotImplementedError

    @abstractmethod
    def score(self, stock, market):
        """
        Calculates the score for a stock using
        the current market conditions.

        Must update stock.score.
        """
        raise NotImplementedError

    def metadata(self):
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "identifier": self.identifier,
        }

    def finalize(self, stock):
        """
        Normalizes the score and assigns a grade.
        """

        normalized = (
            (stock.score / self.max_score) * 100
            if self.max_score else 0
        )

        stock.normalized_score = round(normalized, 2)

        if normalized >= 80:
            stock.grade = "A+"
        elif normalized >= 70:
            stock.grade = "A"
        elif normalized >= 60:
            stock.grade = "B"
        elif normalized >= 50:
            stock.grade = "C"
        else:
            stock.grade = "D"

        return stock