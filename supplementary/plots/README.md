# MATLAB figures

Use MATLAB R2018b or later with Times New Roman. Start in the plots folder. Run draw_revision and draw_screen, then change to the base folder and run draw_trim_diagrams and draw_trim_figures. The included figures use native vector objects. The suffixes in the filenames identify the data source. The article assigns numbers by order of appearance.

| Current figure | File | Script |
|---|---|---|
| 1 | fig1_arch | draw_trim_diagrams |
| 2 | fig2_method | draw_trim_diagrams |
| 3 | fig3_agentdojo_curves | draw_trim_figures |
| 4 | fig4_location | draw_trim_figures |
| 5 | fig5_retention | draw_revision |
| 6 | fig8_screen | draw_screen |
| 7 | fig6_orin_edge | draw_trim_figures |
| 8 | fig7_sensitivity | draw_revision |
| D.1 | figD1_latency | draw_trim_figures |

The screen figure reads ../scale/profiles.csv. The numerical supplement includes the complete derivation of the figure inputs. The file draw_revision.m uses the four rows in retention.csv as the denominator followed by the counts for field deletion, rechecking, sentence expansion and span removal.

