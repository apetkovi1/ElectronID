import sys
import os
from config import cfg
import numpy as np
from sklearn import metrics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import matplotlib.gridspec as gridspec
from os.path import join
import uproot
import pandas
from sklearn.metrics import auc

plot_dir = join("plots", "ROC")

def load_df(h5_file):
   
   df = pandas.read_hdf(h5_file)

#  df = df.query(cfg["selection_base"])
#  df.eval('y = ({0}) + 2 * ({1}) - 1'.format(cfg["selection_bkg"], cfg["selection_sig"]), inplace=True)

   df = df.query("y > -1")

   return df


################
# Basic settings
################

h5_dir = cfg['out_dir']

if not os.path.exists(join(plot_dir, "ROC_h5")):
   os.makedirs(join(plot_dir, "ROC_h5"))

# Enable or disable performance plots
ROC = True

##################
# Other parameters
##################

prop_cycle = plt.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']
colors = colors + ['k'] * 20

for i in range(6):
   colors[6+i] = colors[i]

roccolors = prop_cycle.by_key()['color']
roccolors[2] = roccolors[0]
roccolors[3] = roccolors[1]
roccolors[0] = 'k'
roccolors[1] = '#7f7f7f'

refcolors = ['#17becf'] * 3 + ['#bcbd22'] * 3

plot_args = [
        {"linewidth": 1, "color" : colors[0] , "markersize": 2, "marker": 'o', "linestyle": '-' , 'label': 'wp90'          },
        {"linewidth": 1, "color" : colors[1] , "markersize": 2, "marker": 'o', "linestyle": '-' , 'label': 'wp80'          },
        {"linewidth": 1, "color" : colors[2] , "markersize": 2, "marker": 'o', "linestyle": '-' , 'label': 'wpLoose'       },
        {"linewidth": 1, "color" : colors[3] , "markersize": 2, "marker": 'o', "linestyle": '-' , 'label': 'wp90 w/ iso'   },
        {"linewidth": 1, "color" : colors[4] , "markersize": 2, "marker": 'o', "linestyle": '-' , 'label': 'wp80 w/ iso'   },
        {"linewidth": 1, "color" : colors[5] , "markersize": 2, "marker": 'o', "linestyle": '-' , 'label': 'wpLoose w/ iso'},
        {"linewidth": 0.5, "color" : colors[6] , "markersize": 1, "marker": '.', "linestyle": '--', 'label': ''              },
        {"linewidth": 0.5, "color" : colors[7] , "markersize": 1, "marker": '.', "linestyle": '--', 'label': ''              },
        {"linewidth": 0.5, "color" : colors[8] , "markersize": 1, "marker": '.', "linestyle": '--', 'label': ''              },
        {"linewidth": 0.5, "color" : colors[9] , "markersize": 1, "marker": '.', "linestyle": '--', 'label': ''              },
        {"linewidth": 0.5, "color" : colors[10], "markersize": 1, "marker": '.', "linestyle": '--', 'label': ''              },
        {"linewidth": 0.5, "color" : colors[11], "markersize": 1, "marker": '.', "linestyle": '--', 'label': ''              },
        ]

plot_args_bkg = []

for i in range(len(plot_args)):
   plot_args_bkg.append(plot_args[i].copy())
   plot_args_bkg[i]["label"] = ''

plot_args = [plot_args, plot_args_bkg]

roc_curves = [
              ("2017", "DY_2017UL_ParticleIso"),
              ("2022", "DY_2022_ClusterIso")
             ]

roc_plot_args = {
                 'markeredgewidth': 0,
                 'linewidth': 2,
                }


##################
# Helper functions
##################

def create_axes(yunits=4):
   fig = plt.figure(figsize=(6.4, 4.8))
   gs = gridspec.GridSpec(yunits, 1)
   ax1 = plt.subplot(gs[:2, :])
   ax2 = plt.subplot(gs[2:, :])
   axarr = [ax1, ax2]

   gs.update(wspace=0.025, hspace=0.075)

   plt.setp(ax1.get_xticklabels(), visible = False)

   ax1.grid()
   ax2.grid()

   return ax1,ax2, axarr
   


############
# ROC Curves
############

if ROC:

   print("Making ROC curves")

   for ptrange in ["5","10"]: #for ptrange in ["5", "10"]:
      
      for location in ["EB1","EB2","EE"]: #for location in ["EB1", "EB2", "EE"]:

         print("processing {0} {1}...".format(location, ptrange))

         h5_file_old = h5_dir + "/DY_2017UL_19_03_2021/Summer_17UL_ID_ISO/" + location + "_" + ptrange + '/pt_eta_score.h5'
         h5_file_new = h5_dir + "/DY_2022_ClusterIso/Winter_22_ID_ISO/" + location + "_" + ptrange + '/pt_eta_score.h5' 
            
         df_old = load_df(h5_file_old)
         df_new = load_df(h5_file_new)
         #ax1, axes = create_axes(yunits=2)
         ax1, ax2, axes = create_axes(yunits=3)

         xmin = 60

         yref, xref, thres = metrics.roc_curve(df_old["y"] == 1, df_old["bdt_score_optimized"])  #we make ratio to the old training

         xref = xref * 100
         yref = yref * 100

         k = 0
         auc_values = []
         for yr, lbl in roc_curves:
            if lbl == "DY_2017UL_ParticleIso":
                y, x, _ = metrics.roc_curve(df_old["y"] == 1, df_old["bdt_score_optimized"])
            if lbl == "DY_2022_ClusterIso":
                y, x, _ = metrics.roc_curve(df_new["y"] == 1, df_new["bdt_score_optimized"])
            x = x * 100
            y = y * 100
            if((ptrange == "5") & (location == "EB1")):
             target=0.8164452295491703
            if((ptrange == "5") & (location == "EB2")):
             target=0.803096754509744
            if((ptrange == "5") & (location == "EE")):
             target=0.7437667128195914
            if((ptrange == "10") & (location == "EB1")):
             target=0.9744637118403502
            if((ptrange == "10") & (location == "EB2")):
             target=0.9668337528255658
            if((ptrange == "10") & (location == "EE")):
             target=0.9662211869474129
            index = np.argmax(x >= target*100)
            print(y[index])

            sel = x > xmin

            auc_value = auc(y/100, x/100)
            auc_values.append(auc_value)  # Append the AUC value to the list

            # Modify the label to include the AUC value
            label_with_auc = f'{lbl} (AUC={auc_value:.3f})'
            ax1.semilogy(x[sel], y[sel], color=roccolors[k], label=label_with_auc, **roc_plot_args)
            ax2.plot(x[sel], y[sel] / np.interp(x[sel], xref, yref), color=roccolors[k], **roc_plot_args)
            #auc_value = auc(y[sel]/100, x[sel]/100)
            #print(f"AUC for {lbl}: {auc_value}")
            k = k + 1

         # Styling the plot
         ax1.set_ylabel(r'Background efficiency [%]')
         #ax1.set_xlabel(r'Signal efficiency [%]')

         ax2.set_xlabel(r'Signal efficiency [%]')
         ax2.set_ylabel(r'Ratio')

         ax1.set_ylim(0.101, 100)
         ax2.set_ylim(0.301, 2)

         ax1.legend(loc="upper left", ncol=1)

         ax1.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
         #ax1.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))

         plt.savefig(join(plot_dir, "ROC_h5/{0}_{1}.pdf".format(location, ptrange)), bbox_inches='tight')
         plt.savefig(join(plot_dir, "ROC_h5/{0}_{1}.eps".format(location, ptrange)), bbox_inches='tight')
         #os.system("convert -density 150 -quality 100 " + join(plot_dir, "ROC_h5/2018_{0}_{1}.eps".format(location, ptrange)) + " "
         #                                               + join(plot_dir, "ROC_h5/2018_{0}_{1}.png".format(location, ptrange)))

         plt.close()