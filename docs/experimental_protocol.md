# Experimental protocol

## MetaFood3D

- Primary cohort: 631 valid observations from 108 unique food objects.
- Two RGB views are selected from each object's sorted `Original` image directory (indices 0 and 50).
- Evaluation uses five-fold GroupKFold grouped by `Object_name`.
- Reported metrics are summarized as mean ± sample standard deviation across folds.

## 3DPotatoTwin

- External evaluation cohort: 285 physical tubers.
- Pair construction uses dataset-provided SfM masks and physical-tuber identifiers.
- Five-fold GroupKFold is grouped by physical tuber.
- Multiple pair-level predictions are aggregated at the physical-object level.

## Matched RGB-D comparison

The RGB-D L/W/D baseline is evaluated on the same physical objects, folds, and reference volume targets as the external RGB-based evaluation.

## Data handling

Dataset files are not distributed in this repository. Obtain them from their original sources and follow their terms of use. Do not commit raw data, access tokens, or generated caches.
