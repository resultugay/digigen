from abc import ABC, abstractmethod

class Decoder(ABC):

    @abstractmethod
    def forward(self, *args, **kwargs):
        pass