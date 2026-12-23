"""Report progress as the comparison pipeline encodes usage batches."""

import numpy as np
from languagechange.models.representation.contextualized import ContextualizedModel


class ProgressEncoder(ContextualizedModel):
    """Wrap an encoder without changing the model shared by other sessions."""

    def __init__(self, encoder, total, on_progress):
        self.encoder = encoder
        self.total = total
        self.completed = 0
        self.on_progress = on_progress

    def encode(self, target_usages, batch_size=8):
        batches = []
        for start in range(0, len(target_usages), batch_size):
            batch = target_usages[start:start + batch_size]
            embeddings = self.encoder.encode(batch, batch_size=batch_size)
            if len(embeddings) != len(batch):
                raise ValueError("The encoder returned a different number of embeddings than usages.")
            batches.append(embeddings)
            self.completed += len(batch)
            self.on_progress(self.completed, self.total)
        return np.concatenate(batches, axis=0) if batches else np.empty((0, 0))
