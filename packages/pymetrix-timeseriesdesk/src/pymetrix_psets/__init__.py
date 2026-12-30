"""pymetrix_timeseriesdesk under the name it had while TimeSeriesDesk was called PSETS, so that scripts and saved
projects written then still run. New code imports ``pymetrix_timeseriesdesk``."""

import warnings

from pymetrix_timeseriesdesk import (PLUGIN, TimeSeriesDeskCatalogue, TimeSeriesDeskIssueWarning, __version__,
                                     read_tsdesk, register, tsdesk_vintages)

__maturity__ = "beta"  # as pymetrix_timeseriesdesk

PsetsCatalogue = TimeSeriesDeskCatalogue
PsetsIssueWarning = TimeSeriesDeskIssueWarning
psets_vintages = tsdesk_vintages
read_psets = read_tsdesk

__all__ = ["PLUGIN", "PsetsCatalogue", "PsetsIssueWarning", "__version__", "psets_vintages", "read_psets", "register"]

warnings.warn("pymetrix_psets is now pymetrix_timeseriesdesk (read_tsdesk, tsdesk_vintages, TimeSeriesDeskCatalogue, "
              "TimeSeriesDeskIssueWarning); the former names still work", DeprecationWarning, stacklevel=2)
