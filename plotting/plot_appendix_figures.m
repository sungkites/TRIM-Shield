% Generate appendix experimental figures
% (Boxed axes, inward ticks, Times New Roman, hollow geometric markers,
%  classic orange/red/blue/green palette)

clear; clc; close all;

mdir = fileparts(mfilename('fullpath'));
out_latex = fullfile(fileparts(mdir), 'figures');
out_cn = fullfile(fileparts(mdir), 'figures');

c_orange = [1.00, 0.50, 0.00];
c_red    = [0.92, 0.08, 0.08];
c_blue   = [0.05, 0.15, 0.95];
c_green  = [0.00, 0.78, 0.12];

set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultTextFontName', 'Times New Roman');

%% =========================================================================
% FIGURE D1: Cross-Model Efficiency Across 4 SLM Families (Table D6)
%% =========================================================================
mx = [1, 2, 3, 4];
mlabs = {'Granite-3B', 'Ministral-3B', 'Nemotron-4B', 'Qwen-9B'};

% workspace[8:40] avg latency (s) & travel/inj0 avg latency (s)
ws_df = [42.94, 18.87, 20.60, 34.15];
ws_ts = [ 5.85,  3.47,  4.45,  8.79];
tr_df = [21.76, 15.40, 24.12, 23.25];
tr_ts = [ 7.66,  6.87,  6.99, 11.00];

fd = figure('Units', 'inches', 'Position', [1, 1, 7.6, 3.10], 'Color', 'w', 'Visible', 'off');

% Panel 1: workspace[8:40]
ax1 = axes('Position', [0.085, 0.27, 0.39, 0.62]); hold on;
h1 = plot(mx, ws_df, '-^', 'Color', c_blue,  'LineWidth', 1.3, 'MarkerSize', 5.6, 'MarkerFaceColor', 'none');
h2 = plot(mx, ws_ts, '-d', 'Color', c_green, 'LineWidth', 1.45, 'MarkerSize', 5.8, 'MarkerFaceColor', 'none');
xlim([0.75, 4.25]); ylim([0, 48]);
set(ax1, 'XTick', mx, 'XTickLabel', mlabs);
xlabel('SLM Backbone', 'FontSize', 9.5);
ylabel('Avg. End-to-End Latency (s)', 'FontSize', 9.5);
title('Workspace Subset (4 SLM Families)', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax1, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 8.8, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);

% Panel 2: travel/inj0
ax2 = axes('Position', [0.575, 0.27, 0.39, 0.62]); hold on;
plot(mx, tr_df, '-^', 'Color', c_blue,  'LineWidth', 1.3, 'MarkerSize', 5.6, 'MarkerFaceColor', 'none');
plot(mx, tr_ts, '-d', 'Color', c_green, 'LineWidth', 1.45, 'MarkerSize', 5.8, 'MarkerFaceColor', 'none');
xlim([0.75, 4.25]); ylim([0, 29]);
set(ax2, 'XTick', mx, 'XTickLabel', mlabs);
xlabel('SLM Backbone', 'FontSize', 9.5);
ylabel('Avg. End-to-End Latency (s)', 'FontSize', 9.5);
title('Travel Hijacking Subset (4 SLM Families)', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax2, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 8.8, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);

lgd = legend([h1, h2], {'DataFilter (BF16, 14.96 GB)', 'TRIM-Shield (0 Extra Calls, 0 Harm)'}, ...
    'Orientation', 'horizontal', 'FontSize', 9, 'Box', 'on', 'EdgeColor', 'k');
set(lgd, 'Position', [0.17, 0.025, 0.66, 0.09]);

export_both(fd, out_latex, out_cn, 'figD1_crossmodel_efficiency');
close(fd);

%% =========================================================================
% FIGURE F1: Offline Candidate Retention & R_max Recovery Budget Sensitivity
%% =========================================================================
ff = figure('Units', 'inches', 'Position', [1, 1, 7.6, 3.25], 'Color', 'w', 'Visible', 'off');

% Panel 1: Offline Candidate-Value Retention & Literal Residual (Table D3)
ax1 = axes('Position', [0.085, 0.30, 0.39, 0.59]); hold on;
gx = [1, 2, 3];
r1 = plot(gx, [100.0, 100.0, 100.0], '-^', 'Color', c_blue,   'LineWidth', 1.2, 'MarkerSize', 5.5, 'MarkerFaceColor', 'none');
r2 = plot(gx, [ 65.9,  84.7,  88.2], '-o', 'Color', c_orange, 'LineWidth', 1.2, 'MarkerSize', 5.5, 'MarkerFaceColor', 'none');
r3 = plot(gx, [  3.3,  56.7,  66.7], '-d', 'Color', c_green,  'LineWidth', 1.4, 'MarkerSize', 5.8, 'MarkerFaceColor', 'none');
r4 = plot(gx, [  0.0,  37.1,   0.0], '--s', 'Color', c_red,   'LineWidth', 1.2, 'MarkerSize', 5.5, 'MarkerFaceColor', 'none');
xlim([0.75, 3.25]); ylim([-4, 108]);
set(ax1, 'XTick', [1, 2, 3], 'XTickLabel', {'Field Drop', 'Sent. Drop', 'TRIM-Shield'});
ylabel('Rate (%)', 'FontSize', 9.5);
xlabel('Pruning Granularity', 'FontSize', 9.5);
title('Offline Evidence Retention Audit', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax1, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 9, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);
lg1 = legend([r1, r2, r3, r4], {'Sibling', 'All', 'Flagged', 'Residual'}, ...
    'Orientation', 'horizontal', 'FontSize', 8.2, 'Box', 'on', 'EdgeColor', 'k');
set(lg1, 'Position', [0.045, 0.025, 0.47, 0.085]);

% Panel 2: R_max Sensitivity (Proxy SC & Avg Latency, Table F1)
ax2 = axes('Position', [0.575, 0.30, 0.365, 0.59]); hold on;
rx = [0, 1, 2, 3];
yyaxis left
s1 = plot(rx, [68.75, 100.0, 100.0, 100.0], '-d', 'Color', c_green, 'LineWidth', 1.4, 'MarkerSize', 5.8, 'MarkerFaceColor', 'none');
ylim([60, 106]);
ylabel('Proxy SC (%)', 'FontSize', 9.5, 'Color', 'k');
set(ax2, 'YColor', 'k');

yyaxis right
s2 = plot(rx, [5.56, 4.70, 4.69, 4.63], '-s', 'Color', c_red, 'LineWidth', 1.2, 'MarkerSize', 5.5, 'MarkerFaceColor', 'none');
ylim([4.2, 6.0]);
ylabel('Avg. Latency (s)', 'FontSize', 9.5, 'Color', 'k');
set(ax2, 'YColor', 'k');

xlim([-0.25, 3.25]);
set(ax2, 'XTick', [0, 1, 2, 3]);
xlabel('Recovery Budget R_{max}', 'FontSize', 9.5);
title('Recovery Budget Sensitivity', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax2, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 9, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);
lg2 = legend([s1, s2], {'Proxy SC (%)', 'Avg. Latency (s)'}, ...
    'Orientation', 'horizontal', 'FontSize', 8.2, 'Box', 'on', 'EdgeColor', 'k');
set(lg2, 'Position', [0.585, 0.025, 0.35, 0.085]);

export_both(ff, out_latex, out_cn, 'figF1_retention_rmax');
close(ff);

disp('ALL APPENDIX MATLAB FIGURES GENERATED SUCCESSFULLY!');

function export_both(fig, d1, d2, stem)
    set(fig, 'PaperPositionMode', 'auto');
    pos = get(fig, 'Position');
    set(fig, 'PaperUnits', 'inches', 'PaperSize', [pos(3), pos(4)]);
    for k = 1:2
        if k == 1, d = d1; else, d = d2; end
        print(fig, fullfile(d, [stem '.pdf']), '-dpdf', '-r300');
        print(fig, fullfile(d, [stem '.png']), '-dpng', '-r300');
    end
end
