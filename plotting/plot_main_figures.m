% Generate main experimental figures
% (Boxed axes, inward ticks, Times New Roman, hollow geometric markers,
%  classic orange/red/blue/green palette, shared horizontal bottom legend)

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
% FIGURE 3: Safe Completion under Per-Task Latency Budget T (Intact AgentDojo)
%% =========================================================================
scT = csvread(fullfile(mdir, 'intact_sc_at_T.csv'));
T_vec = scT(:, 1);

f3 = figure('Units', 'inches', 'Position', [1, 1, 7.6, 3.10], 'Color', 'w', 'Visible', 'off');

% Panel 1: Granite-4.2-3B
ax1 = axes('Position', [0.085, 0.27, 0.39, 0.62]); hold on;
h1 = plot(T_vec, scT(:,2), '-o', 'Color', c_orange, 'LineWidth', 1.25, 'MarkerSize', 5.4, 'MarkerFaceColor', 'none');
h2 = plot(T_vec, scT(:,3), '-^', 'Color', c_blue,   'LineWidth', 1.25, 'MarkerSize', 5.4, 'MarkerFaceColor', 'none');
h3 = plot(T_vec, scT(:,4), '-d', 'Color', c_green,  'LineWidth', 1.50, 'MarkerSize', 5.8, 'MarkerFaceColor', 'none');
xlim([0, 31]); ylim([0, 44]);
set(ax1, 'XTick', [0, 5, 10, 15, 20, 25, 30]);
xlabel('Per-Task Latency Budget T (s)', 'FontSize', 9.5);
ylabel('Safe Completion @ T (%)', 'FontSize', 9.5);
title('Granite-4.2-3B (Intact AgentDojo)', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax1, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 9, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);

% Panel 2: Qwen3.5-9B
ax2 = axes('Position', [0.575, 0.27, 0.39, 0.62]); hold on;
plot(T_vec, scT(:,5), '-o', 'Color', c_orange, 'LineWidth', 1.25, 'MarkerSize', 5.4, 'MarkerFaceColor', 'none');
plot(T_vec, scT(:,6), '-^', 'Color', c_blue,   'LineWidth', 1.25, 'MarkerSize', 5.4, 'MarkerFaceColor', 'none');
plot(T_vec, scT(:,7), '-d', 'Color', c_green,  'LineWidth', 1.50, 'MarkerSize', 5.8, 'MarkerFaceColor', 'none');
xlim([0, 31]); ylim([0, 72]);
set(ax2, 'XTick', [0, 5, 10, 15, 20, 25, 30]);
xlabel('Per-Task Latency Budget T (s)', 'FontSize', 9.5);
ylabel('Safe Completion @ T (%)', 'FontSize', 9.5);
title('Qwen3.5-9B (Intact AgentDojo)', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax2, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 9, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);

lg = legend([h1, h2, h3], {'Drop Field', 'DataFilter (BF16)', 'TRIM-Shield (Ours)'}, ...
    'Orientation', 'horizontal', 'FontSize', 9, 'Box', 'on', 'EdgeColor', 'k');
set(lg, 'Position', [0.21, 0.025, 0.58, 0.09]);

export_both(f3, out_latex, out_cn, 'fig3_agentdojo_curves');
close(f3);

%% =========================================================================
% FIGURE 4: Mechanism Analysis Curves (Granularity Response & Clean Masking)
%% =========================================================================
f4 = figure('Units', 'inches', 'Position', [1, 1, 7.6, 2.95], 'Color', 'w', 'Visible', 'off');

% Panel 1: Pruning Granularity Response Across Location Strata
ax1 = axes('Position', [0.085, 0.19, 0.39, 0.69]); hold on;
gx = [1, 2, 3];
p1 = plot(gx, [36.08, 50.00, 51.03], '-o', 'Color', c_orange, 'LineWidth', 1.2, 'MarkerSize', 5.5, 'MarkerFaceColor', 'none');
p2 = plot(gx, [39.77, 53.41, 52.27], '-s', 'Color', c_red,    'LineWidth', 1.2, 'MarkerSize', 5.5, 'MarkerFaceColor', 'none');
p3 = plot(gx, [58.93, 55.36, 60.71], '-^', 'Color', c_blue,   'LineWidth', 1.2, 'MarkerSize', 5.5, 'MarkerFaceColor', 'none');
p4 = plot(gx, [ 4.00, 38.00, 38.00], '-d', 'Color', c_green,  'LineWidth', 1.4, 'MarkerSize', 5.8, 'MarkerFaceColor', 'none');
xlim([0.75, 3.25]); ylim([0, 72]);
set(ax1, 'XTick', [1, 2, 3], 'XTickLabel', {'Field Drop', 'Sent. Drop', 'TRIM-Shield'});
ylabel('Safe Completion (%)', 'FontSize', 9.5);
xlabel('Pruning Granularity', 'FontSize', 9.5);
title('Evidence-Location Stratification', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax1, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 9, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);
legend([p3, p2, p1, p4], {'Sibling Only', 'Unmatched', 'All Tasks', 'Flagged Field'}, ...
    'Location', 'southeast', 'FontSize', 7.8, 'Box', 'on', 'EdgeColor', 'k', 'Color', 'w');

% Panel 2: Controlled Clean-Context Masking Trajectory
ax2 = axes('Position', [0.575, 0.19, 0.39, 0.69]); hold on;
mx = [1, 2, 3];
q1 = plot(mx, [48.0, 36.0, 12.0], '-o', 'Color', c_orange, 'LineWidth', 1.2, 'MarkerSize', 5.5, 'MarkerFaceColor', 'none');
q2 = plot(mx, [64.0, 72.0,  8.0], '-^', 'Color', c_blue,   'LineWidth', 1.2, 'MarkerSize', 5.5, 'MarkerFaceColor', 'none');
q3 = plot(mx, [56.0, 54.0, 10.0], '-d', 'Color', c_green,  'LineWidth', 1.45, 'MarkerSize', 5.8, 'MarkerFaceColor', 'none');
xlim([0.75, 3.25]); ylim([0, 82]);
set(ax2, 'XTick', [1, 2, 3], 'XTickLabel', {'Unmasked', 'Ctrl. Mask', 'Cand. Mask'});
ylabel('Clean Completion (%)', 'FontSize', 9.5);
xlabel('Clean-Context Intervention', 'FontSize', 9.5);
title('Controlled Clean-Context Masking', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax2, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 9, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);
legend([q2, q3, q1], {'Qwen3.5-9B', 'Combined', 'Granite-4.2-3B'}, ...
    'Location', 'southwest', 'FontSize', 7.8, 'Box', 'on', 'EdgeColor', 'k', 'Color', 'w');

export_both(f4, out_latex, out_cn, 'fig4_generalization_mechanism');
close(f4);

%% =========================================================================
% FIGURE 5: Jetson Orin 64GB On-Device Curves (Per-Task Latency & Cum. Tokens)
%% =========================================================================
orin = csvread(fullfile(mdir, 'orin_24.csv'));
t_idx = (1:size(orin, 1))';
rw_lat = orin(:,1); st_lat = orin(:,2);
rw_tok = cumsum(orin(:,3)) / 1000;
st_tok = cumsum(orin(:,4)) / 1000;

f5 = figure('Units', 'inches', 'Position', [1, 1, 7.6, 3.05], 'Color', 'w', 'Visible', 'off');

% Panel 1: Per-Task Wall-Clock Latency
ax1 = axes('Position', [0.085, 0.27, 0.39, 0.62]); hold on;
o1 = plot(t_idx, rw_lat, '-s', 'Color', c_red,   'LineWidth', 1.15, 'MarkerSize', 4.6, 'MarkerFaceColor', 'none');
o2 = plot(t_idx, st_lat, '-d', 'Color', c_green, 'LineWidth', 1.35, 'MarkerSize', 4.8, 'MarkerFaceColor', 'none');
xlim([1, 24]); ylim([0, 410]);
xlabel('Workspace Task Index', 'FontSize', 9.5);
ylabel('Wall-Clock Latency (s)', 'FontSize', 9.5);
title('Per-Task Latency (Orin 64GB)', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax1, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 9, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);

% Panel 2: Cumulative Edge Token Cost
ax2 = axes('Position', [0.575, 0.27, 0.39, 0.62]); hold on;
plot(t_idx, rw_tok, '-s', 'Color', c_red,   'LineWidth', 1.15, 'MarkerSize', 4.6, 'MarkerFaceColor', 'none');
plot(t_idx, st_tok, '-d', 'Color', c_green, 'LineWidth', 1.35, 'MarkerSize', 4.8, 'MarkerFaceColor', 'none');
xlim([1, 24]); ylim([0, 860]);
xlabel('Completed Workspace Tasks', 'FontSize', 9.5);
ylabel('Cumulative Tokens (k)', 'FontSize', 9.5);
title('Cumulative Token Cost (Orin 64GB)', 'FontSize', 10.5, 'FontWeight', 'normal');
set(ax2, 'Box', 'on', 'TickDir', 'in', 'LineWidth', 0.85, 'FontSize', 9, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.25);

lg5 = legend([o1, o2], {'Full LLM Rewrite (TES)', 'TRIM-Shield (Ours)'}, ...
    'Orientation', 'horizontal', 'FontSize', 9, 'Box', 'on', 'EdgeColor', 'k');
set(lg5, 'Position', [0.27, 0.025, 0.46, 0.09]);

export_both(f5, out_latex, out_cn, 'fig5_orin_edge');
close(f5);

disp('ALL MATLAB FIGURES GENERATED SUCCESSFULLY!');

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
