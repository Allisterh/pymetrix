"""Statistics and tests. Each test lives with what it tests and returns a TestResult."""

from .base import Test, TestResult, available_tests, register, run_test
from .compare import compare
from .data_tests import ADF, KPSS, EngleGranger, PhillipsOuliaris
from .panel_tests import CIPS, Breitung, FisherADF, Hadri, ImPesaranShin, LevinLinChu
from .panel_cointegration import Kao, Pedroni, Westerlund
from .equation_tests import (
    ARCH,
    RESET,
    BreuschGodfrey,
    BreuschPagan,
    Chow,
    Endogeneity,
    FirstStage,
    HansenJ,
    JarqueBera,
    LjungBox,
    NeuralNetwork,
    Sargan,
    Wald,
    White,
    diagnostics,
)
from .forecast import forecast_accuracy
from .calibration import crps_quantiles, knuppel, pit_histogram, pit_uniformity, rossi_sekhposyan
from .predictive import Predictive
from .density import berkowitz, crps_mixture, crps_normal, crps_sample, log_score_mixture, log_score_normal, log_score_sample, pit_mixture, pit_normal, pit_sample
from .evaluation import (binary_log_score, binary_scores, brier_score, christoffersen, clark_west, dynamic_quantile, encompassing, giacomini_white,
                         kuipers_score, kupiec,
                         linex_loss, linlin_loss, mincer_zarnowitz, model_confidence_set, murphy_decomposition, pesaran_timmermann, roc_auc, roc_curve,
                         spa, stepm)
from .signals import (ClassificationTable, EarlyWarning, ROCAnalysis, ThresholdChoice, choose_threshold, classification_table, early_warning, event_windows,
                      roc_analysis, roc_compare, roc_test, wilson_interval)
from .stability import CUSUM, CUSUMSQ
from .breaks import QuandtAndrews, StructuralBreaks, bai_perron
from .var_tests import Granger, Portmanteau, VARNormality
from .timeseries import OrderSelection, acf, pacf, select_order
from .unit_root_extra import ERSPointOptimal, NgPerron, PerronBreak
from .omitted import omitted_variables

__all__ = [
    "ADF", "DFGLS", "KPSS", "EngleGranger", "PhillipsOuliaris", "PhillipsPerron", "VarianceRatio", "ZivotAndrews", "ARCH", "CUSUM", "CUSUMSQ", "QuandtAndrews", "StructuralBreaks", "bai_perron", "Granger", "Portmanteau", "VARNormality", "RESET", "BreuschGodfrey", "BreuschPagan", "Chow", "Endogeneity", "FirstStage",
    "JarqueBera", "LjungBox", "Sargan", "Test",
    # the panel tests and the two equation tests run by name (data.test("cips", ...)), public as the others are
    "Breitung", "CIPS", "FisherADF", "Hadri", "ImPesaranShin", "LevinLinChu", "Kao", "Pedroni", "Westerlund", "HansenJ",
    "NeuralNetwork", "TestResult", "Wald", "White", "available_tests", "compare",
    "OrderSelection", "acf", "diagnostics", "forecast_accuracy", "pacf", "register", "run_test", "select_order",
    "berkowitz", "crps_mixture", "crps_normal", "crps_sample", "log_score_mixture", "log_score_normal", "log_score_sample", "pit_mixture",
    "pit_normal", "pit_sample", "Predictive", "crps_quantiles", "knuppel", "pit_histogram", "pit_uniformity", "rossi_sekhposyan",
    "christoffersen", "clark_west", "kupiec", "dynamic_quantile", "encompassing", "giacomini_white", "mincer_zarnowitz", "model_confidence_set", "spa",
    "binary_log_score", "binary_scores", "brier_score", "kuipers_score", "linex_loss", "linlin_loss", "murphy_decomposition", "pesaran_timmermann", "roc_auc",
    "roc_curve", "stepm", "ClassificationTable", "EarlyWarning", "ROCAnalysis", "ThresholdChoice", "choose_threshold", "classification_table",
    "early_warning", "event_windows", "roc_analysis", "roc_compare", "roc_test", "wilson_interval", "NgPerron", "ERSPointOptimal", "PerronBreak", "omitted_variables",
]


_PLUGIN_TESTS = {"DFGLS", "PhillipsPerron", "VarianceRatio", "ZivotAndrews"}  # in the bundled arch plugin


def __getattr__(name: str):
    if name in _PLUGIN_TESTS:
        from ..ext import arch

        return getattr(arch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
