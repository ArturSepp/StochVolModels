"""Chart returns and peak-to-current drawdowns on common closing dates."""
import os
import pandas as pd


def draw(daily, out):
    os.environ['MPLCONFIGDIR'] = str(out/'mpl')
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, gray, teal, rust = '#163652', '#536778', '#00796F', '#AE4F29'
    mpl.rcParams.update({'pdf.fonttype':42, 'font.size':9.5, 'text.color':ink})
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 4.1), sharex='col')
    fig.subplots_adjust(left=.088, right=.99, top=.813, bottom=.085, wspace=.145, hspace=.14)
    series = [
        ('60/40 + BRC', '80% 60/40 + 20% BRC', rust, '-', 1.5),
        ('60/40 + autocall', '80% 60/40 + 20% US autocall', teal, '-', 1.55),
        ('60/40', '60/40 benchmark', ink, (0,(3.5,2.1)), 1.32),
    ]
    ticks = [['2020-01-31','2020-02-14','2020-02-28','2020-03-16','2020-03-31'],
             ['2024-01-31','2024-04-30','2024-07-31','2024-10-31','2025-01-31']]
    limits = [[(-24,5), (-2,16)], [(-25.5,1.2), (-5.95,.28)]]
    y_ticks = [[[-20,-15,-10,-5,0], [0,5,10,15]], [[-24,-18,-12,-6,0], [-5,-4,-3,-2,-1,0]]]
    for col, (window, title) in enumerate([('selloff','2020 sell-off'),('rally','2024–25 rally')]):
        axes[0,col].set_title(title, loc='left', weight='bold', fontsize=11, pad=5, color=ink)
        dates = pd.to_datetime(ticks[col])
        x = daily[(daily.window == window) & daily.common_close]
        for row, metric in enumerate(['total_return_pct','common_drawdown_pct']):
            ax = axes[row,col]
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=4, labelsize=9, colors=gray)
            ax.grid(axis='y', color='#DAE3E9', lw=.65)
            ax.axhline(0, color='#889EAD', lw=.9)
            ax.set_xticks(dates, dates.strftime('%d %b' if col==0 else '%b %y'))
            ax.set_xlim(dates[0], dates[-1]+(dates[-1]-dates[0])*.04)
            ax.set_ylim(limits[row][col])
            ax.set_yticks(y_ticks[row][col])
            if col == 0:
                ax.set_ylabel(['Total return (%)','Drawdown (%)'][row], labelpad=4, color=ink, fontsize=9.9)
            for name, label, color, ls, width in series:
                y = x[x.portfolio==name].set_index('date')[metric]
                assert y.notna().all()
                ax.plot(y.index, y, color=color, lw=width, ls=ls)
                if row:
                    ax.plot(y.idxmin(), y.min(), marker='o', ms=4.7, color=color,
                            markeredgecolor='white', markeredgewidth=.55, zorder=4)
    legend_order = [series[2], series[0], series[1]]
    fig.legend([Line2D([],[], color=c, lw=1.9, ls=ls) for _,_,c,ls,_ in legend_order],
               [label for _,label,_,_,_ in legend_order], loc='upper center', ncol=3, frameon=False,
               borderaxespad=.08, columnspacing=1.6, handlelength=2.3, handletextpad=.5, fontsize=9.8)
    fig.savefig(out/'paper/figures/client_stress.pdf', metadata={'CreationDate':None, 'ModDate':None})
    plt.close(fig)

