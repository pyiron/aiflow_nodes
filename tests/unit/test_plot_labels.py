"""Axis labels of Plot, carried over by MergePlots."""

from aiflow_nodes.plotting import InputPlotOptions, MergePlots, Plot


def test_plot_and_merge_plots_keep_axis_labels():
    options = InputPlotOptions(x_label="r (Å)", y_label="g(r)", legend_label="a").run()
    fig1 = Plot(y=[1.0, 2.0], x=[0.0, 1.0], options=options).run()
    fig2 = Plot(y=[2.0, 1.0], x=[0.0, 1.0]).run()  # no labels

    assert fig1.axes[0].get_xlabel() == "r (Å)"
    assert fig1.axes[0].get_ylabel() == "g(r)"

    merged = MergePlots._original_func(figures={"fig1": fig2, "fig2": fig1})
    assert merged.axes[0].get_xlabel() == "r (Å)"
    assert merged.axes[0].get_ylabel() == "g(r)"
