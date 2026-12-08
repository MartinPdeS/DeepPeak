"""Common Matplotlib options for DeepPeak figure-producing methods."""

from functools import wraps
import matplotlib.pyplot as plt


def figure_options(plot):
    """Apply display, export, and axis options to a function returning a figure."""

    @wraps(plot)
    def wrapped(*args, show=True, save_as=None, figure_size=None, tight_layout=True, xscale=None, yscale=None, xlim=None, ylim=None, style=None, **kwargs):
        with plt.style.context({} if style is None else style):
            figure = plot(*args, **kwargs)
            for axis in figure.axes:
                if xscale is not None:
                    axis.set_xscale(xscale)
                if yscale is not None:
                    axis.set_yscale(yscale)
                if xlim is not None:
                    axis.set_xlim(xlim)
                if ylim is not None:
                    axis.set_ylim(ylim)
            if figure_size is not None:
                figure.set_size_inches(figure_size)
            if tight_layout:
                figure.tight_layout()
            if save_as is not None:
                figure.savefig(save_as, dpi=300)
            if show:
                plt.show()
            return figure

    wrapped.__doc__ = (
        (plot.__doc__ or "")
        + """

    Other Parameters
    ----------------
    show : bool, default=True
        Display the completed figure.
    save_as : path-like, optional
        Save the figure at 300 dpi.
    figure_size : pair of float, optional
        Figure width and height in inches.
    tight_layout : bool, default=True
        Adjust spacing between subplots.
    xscale, yscale : str, optional
        Matplotlib scale names applied to every axis.
    xlim, ylim : pair of float, optional
        Coordinate limits applied to every axis.
    style : str or dict, optional
        Matplotlib style applied while drawing. Defaults to the active style.
    """
    )
    return wrapped
