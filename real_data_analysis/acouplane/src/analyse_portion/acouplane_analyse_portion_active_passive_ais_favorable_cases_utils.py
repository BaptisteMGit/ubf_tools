#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :   acouplane_analyse_portion_generate_diag_all_intersections.py
@Time    :   2026/09/29 08:57:41
@Author  :   Menetrier Baptiste
@Version :   1.0
@Contact :   baptiste.menetrier@ecole-navale.fr
@Desc    :   Utilities to study active / passsive ais cases.
"""

# ======================================================================================================================
# Import
# ======================================================================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from publication.publication_figure import set_subfigures_abc_labels, color
from real_data_analysis.acouplane.src.acouplane_cst import *
from real_data_analysis.acouplane.src.acouplane_utils import plot_portion_tir_pos
from real_data_analysis.acouplane.src.acouplane_plot_mfp import (
    _combined_surfaces_and_positions,
)


def init_directories(portion_id=5):

    ROOT_IMG_PORTION = os.path.join(
        ROOT_ACOUPLANE_PROCESSED_IMG_DIR, f"portion{portion_id}"
    )
    ROOT_IMG_PORTION_RESULTS_ACTIVE_PASSIVE_AIS = os.path.join(
        ROOT_IMG_PORTION, "results_portion_active_passive_ais"
    )
    ROOT_IMG_PORTION_RESULTS_ACTIVE_PASSIVE_AIS_FAV_CASES = os.path.join(
        ROOT_IMG_PORTION_RESULTS_ACTIVE_PASSIVE_AIS, "fav_cases"
    )
    os.makedirs(ROOT_IMG_PORTION_RESULTS_ACTIVE_PASSIVE_AIS_FAV_CASES, exist_ok=True)

    return (
        ROOT_IMG_PORTION,
        ROOT_IMG_PORTION_RESULTS_ACTIVE_PASSIVE_AIS,
        ROOT_IMG_PORTION_RESULTS_ACTIVE_PASSIVE_AIS_FAV_CASES,
    )


def plot_event_traj(portion, portion_event):
    # Plot
    fig, ax = plot_portion_tir_pos(portion_tree=portion)
    ax.add_patch(
        Rectangle(
            (portion_event.box_lon_min, portion_event.box_lat_min),
            portion_event.box_lon_max - portion_event.box_lon_min,
            portion_event.box_lat_max - portion_event.box_lat_min,
            fc="none",
            ec="k",
            lw=5,
            label="Selected area",
        )
    )

    for name, node in portion_event.position.children.items():
        ds_position_section = node.to_dataset()
        plt.plot(
            ds_position_section.lon,
            ds_position_section.lat,
            "-x",
            markersize=2,
            label=f"Event {ds_position_section.event_id}",
        )

    ax.legend()
    legend = ax.get_legend()

    if legend is not None:
        handles = legend.legend_handles
        labels = [text.get_text() for text in legend.get_texts()]

        legend.remove()

        ax.legend(
            handles,
            labels,
            loc="upper right",
            fontsize=16,
            ncols=2,
        )

    return fig, ax


def extract_single_event(portion_event, event_id):
    portion_se = portion_event.match(f"*event_{event_id}")
    portion_se.attrs = portion_event.attrs
    return portion_se


def get_event_mfp_res(df_mfp_res, event_id):
    df_mfp_res_ev = df_mfp_res.loc[df_mfp_res["event"] == f"event_{event_id}"]
    return df_mfp_res_ev


def get_event_mfp_res_comb_and_kind(
    df_mfp_res_ev, receivers=["obs2"], kind="theta_gamma_centered"
):
    receivers = np.atleast_1d(receivers)
    combination = " + ".join(receivers)
    res = df_mfp_res_ev.loc[df_mfp_res_ev["combination"] == combination]
    res = res.loc[np.logical_or(res["kind"] == kind, res["kind"] == "theoretical")]

    return res


def get_intersections_results(
    portion_mfp_se,
    library_sections,
    receivers="obs2",
    metric="theta_gamma_centered",
    combination_method="mean_surfaces",
):

    n_library = library_sections.size
    # Dedicated arrays (one element per library section)
    target_dt_lib_arr = np.full(n_library, np.datetime64("NaT"), dtype="datetime64[ns]")
    target_dt_event_arr = np.full(
        n_library, np.datetime64("NaT"), dtype="datetime64[ns]"
    )
    guess_dt_lib_arr = np.full(n_library, np.datetime64("NaT"), dtype="datetime64[ns]")
    guess_dt_event_arr = np.full(
        n_library, np.datetime64("NaT"), dtype="datetime64[ns]"
    )
    err_time_along_lib_s_arr = np.full(n_library, np.nan)
    err_time_along_event_s_arr = np.full(n_library, np.nan)

    # Get combined ambiguity surface
    combined = {}

    for il, library in enumerate(library_sections):
        node = portion_mfp_se.mfp_intersection[library]
        ds_mfp = node[list(node.children)[0]]
        ds_combined, target_dt, guess_dt = _combined_surfaces_and_positions(
            ds_mfp, rcv_combination=receivers, method=combination_method
        )
        combined[library] = ds_combined

        # Target
        target_dt_lib, target_dt_event = target_dt
        # print(
        #     f"[{library}] Target intersection datetime : \n\t Along library {target_dt_lib} \n\t Along event {target_dt_event}"
        # )
        target_dt_lib_arr[il] = target_dt_lib
        target_dt_event_arr[il] = target_dt_event

        # Guess
        guess_dt_lib, guess_dt_event = guess_dt[metric]
        # print(
        #     f"[{library}] Guess intersection datetime : \n\t Along library {guess_dt_lib} \n\t Along event {guess_dt_event}"
        # )
        guess_dt_lib_arr[il] = guess_dt_lib
        guess_dt_event_arr[il] = guess_dt_event

        err_time_along_lib_ns = target_dt_lib - guess_dt_lib
        err_time_along_lib_s_arr[il] = err_time_along_lib_ns / np.timedelta64(1, "s")
        err_time_along_event_ns = target_dt_event - guess_dt_event
        err_time_along_event_s_arr[il] = err_time_along_event_ns / np.timedelta64(
            1, "s"
        )

    return (
        combined,
        target_dt_lib_arr,
        target_dt_event_arr,
        guess_dt_lib_arr,
        guess_dt_event_arr,
        err_time_along_lib_s_arr,
        err_time_along_event_s_arr,
    )


def plot_all_surfaces(
    combined,
    target_dt_lib_arr,
    target_dt_event_arr,
    guess_dt_lib_arr,
    guess_dt_event_arr,
    metric="theta_gamma_centered",
    x_dim="library_datetime",
    ambiguity_max_quantile=0.95,
    ambiguity_cmap="Grays_r",
):
    # Common color scale of the metric column (real distance: fixed scale)
    d_real_vmin, d_real_vmax = 0, 200
    all_values = np.concatenate(
        [ds[f"d_{metric}"].values.ravel() for ds in combined.values()]
    )
    all_values = all_values[np.isfinite(all_values)]
    metric_vmin = all_values.min()
    metric_vmax = np.quantile(all_values, ambiguity_max_quantile)

    library_sections = list(combined.keys())
    n_library = len(library_sections)
    # 3) Figure: the x axis (library datetimes) differs between sections -> sharex=False
    fig, axs = plt.subplots(
        n_library,
        2,
        figsize=(20, 20),
        sharex=False,
        sharey=True,
        layout="constrained",
    )
    axs = np.atleast_2d(axs)

    for il, library in enumerate(library_sections):
        ds_combined = combined[library]

        # add_colorbar=False: a single colorbar per column is added below
        mesh_real = ds_combined.d_real.plot(
            x=x_dim,
            cmap=ambiguity_cmap,
            ax=axs[il, 0],
            vmin=d_real_vmin,
            vmax=d_real_vmax,
            add_colorbar=False,
        )
        mesh_metric = ds_combined[f"d_{metric}"].plot(
            x=x_dim,
            cmap=ambiguity_cmap,
            ax=axs[il, 1],
            vmin=metric_vmin,
            vmax=metric_vmax,
            add_colorbar=False,
        )

        # Target position on both columns (x: along library, y: along event)
        if not np.isnat(target_dt_lib_arr[il]):
            for ax in axs[il]:
                ax.scatter(
                    target_dt_lib_arr[il],
                    target_dt_event_arr[il],
                    marker="s",
                    s=400,
                    facecolors="none",
                    edgecolors="r",
                    linewidth=3,
                    label="Target",
                )

        # Guess position on the metric column only
        if not np.isnat(guess_dt_lib_arr[il]):
            axs[il, 1].scatter(
                guess_dt_lib_arr[il],
                guess_dt_event_arr[il],
                marker="o",
                s=200,
                facecolors="none",
                edgecolors="m",
                linewidth=3,
                label="Guess",
            )

        #
        # axs[il, 0].set_title(library)
        # axs[il, 1].set_title(library)
        for ax in axs[il]:
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_title(library)

    # Legend once (first row)
    axs[0, 0].legend(loc="upper right")
    axs[0, 1].legend(loc="upper right")

    # 4) One horizontal colorbar above each column (label = name and unit of the variable)
    def colorbar_label(da):
        label = da.attrs.get("long_name", da.name)
        if "units" in da.attrs:
            label += f" [{da.attrs['units']}]"
        return label

    last = combined[library_sections[-1]]
    for column, (mesh, da) in enumerate(
        [(mesh_real, last.d_real), (mesh_metric, last[f"d_{metric}"])]
    ):
        cbar = fig.colorbar(
            mesh,
            ax=axs[:, column],
            location="top",
            orientation="horizontal",
            shrink=0.8,
            aspect=40,
        )
        cbar.set_label(colorbar_label(da))

    return fig, axs


def diag_all_intersections(
    portion_mfp_se,
    df_mfp_res_se,
    receivers=["obs2"],
    metric="theta_gamma_centered",
    x_dim="library_datetime",
    combination_method="mean_surfaces",
    ambiguity_max_quantile=0.95,
    ambiguity_cmap="Grays_r",
    err_time_outliers_th_s=60,
):
    # Ensure receivers is at least 1D
    receivers = np.atleast_1d(receivers)

    # Extract results info for selected receivers combination and kind
    res_se = get_event_mfp_res_comb_and_kind(
        df_mfp_res_se, receivers=receivers, kind=metric
    )
    # print(res_se)

    # event = res_se["event"].unique()[0]
    library_sections = res_se["library"].unique()
    # Sort library sections by increasing crossing dt
    ev_intersection_dt = res_se.loc[res_se["kind"] == "theoretical"]["datetime2"]
    idx_sorted_intersections = np.argsort(ev_intersection_dt)
    library_sections = library_sections[idx_sorted_intersections]
    # n_library = library_sections.size

    # Get all combined surfaces and associated pos errors
    (
        combined,
        target_dt_lib_arr,
        target_dt_event_arr,
        guess_dt_lib_arr,
        guess_dt_event_arr,
        err_time_along_lib_s_arr,
        err_time_along_event_s_arr,
    ) = get_intersections_results(
        portion_mfp_se,
        library_sections,
        metric=metric,
        receivers=receivers,
        combination_method=combination_method,
    )

    # Plot ambiguity surfaces
    fig_amb, axs_amb = plot_all_surfaces(
        combined,
        target_dt_lib_arr,
        target_dt_event_arr,
        guess_dt_lib_arr,
        guess_dt_event_arr,
        metric=metric,
        x_dim=x_dim,
        ambiguity_max_quantile=ambiguity_max_quantile,
        ambiguity_cmap=ambiguity_cmap,
    )

    # Mean time error
    err_time_along_lib_s_mean = np.mean(err_time_along_lib_s_arr)
    err_time_along_event_s_mean = np.mean(err_time_along_event_s_arr)
    print(f"Mean err along library {err_time_along_lib_s_mean} s")
    print(f"Mean err along event {err_time_along_event_s_mean} s")

    # Mean errors without outliers
    idx_no_outliers = np.logical_and(
        np.abs(err_time_along_lib_s_arr) <= err_time_outliers_th_s,
        np.abs(err_time_along_event_s_arr) <= err_time_outliers_th_s,
    )
    err_time_along_lib_s_arr_no_outliers = err_time_along_lib_s_arr[idx_no_outliers]
    err_time_along_event_s_arr_no_outliers = err_time_along_event_s_arr[idx_no_outliers]
    err_time_along_lib_s_mean_no_outliers = np.mean(
        err_time_along_lib_s_arr_no_outliers
    )
    err_time_along_event_s_mean_no_outliers = np.mean(
        err_time_along_event_s_arr_no_outliers
    )
    print(
        f"Mean err along library (no outliers) {err_time_along_lib_s_mean_no_outliers} s"
    )
    print(
        f"Mean err along event (no outliers) {err_time_along_event_s_mean_no_outliers} s"
    )

    # Traduce time along event into

    # TODO : eventualy remove those debuging lines
    # targ_pos_lib_lon = portion_mfp_se.mfp_intersection[library_sections[0]].event_28.sel(
    #     library_datetime=target_dt_lib_arr[0]
    # ).library_lon.values
    # targ_pos_lib_lat = portion_mfp_se.mfp_intersection[library_sections[0]].event_28.sel(
    #     library_datetime=target_dt_lib_arr[0]
    # ).library_lat.values

    # guess_pos_lib_lon = (
    #     portion_mfp_se.mfp_intersection[library_sections[0]]
    #     .event_28.sel(library_datetime=guess_dt_lib_arr[0])
    #     .library_lon.values
    # )
    # guess_pos_lib_lat = (
    #     portion_mfp_se.mfp_intersection[library_sections[0]]
    #     .event_28.sel(library_datetime=guess_dt_lib_arr[0])
    #     .library_lat.values
    # )

    # from real_data_analysis.acouplane.src.acouplane_localization import (
    #     _geodesic_distance_m,
    # )

    # d = _geodesic_distance_m(
    #     lon1=targ_pos_lib_lon,
    #     lat1=targ_pos_lib_lat,
    #     lon2=guess_pos_lib_lon,
    #     lat2=guess_pos_lib_lat,
    # )

    # lon1 = (
    #     portion_mfp_se.mfp_intersection[library_sections[0]]
    #     .event_28.isel(library_datetime=0)
    #     .library_lon.values
    # )
    # lat1 = (
    #     portion_mfp_se.mfp_intersection[library_sections[0]]
    #     .event_28.isel(library_datetime=0)
    #     .library_lat.values
    # )
    # lon2 = (
    #     portion_mfp_se.mfp_intersection[library_sections[0]]
    #     .event_28.isel(library_datetime=10)
    #     .library_lon.values
    # )
    # lat2 = (
    #     portion_mfp_se.mfp_intersection[library_sections[0]]
    #     .event_28.isel(library_datetime=10)
    #     .library_lat.values
    # )

    # d = _geodesic_distance_m(
    #     lon1=lon1,
    #     lat1=lat1,
    #     lon2=lon2,
    #     lat2=lat2,
    # )

    # Position error along library axis sorted by event datetime
    err_pos_along_library = res_se.loc[res_se["kind"] == metric]
    err_pos_along_library = np.asarray(
        [
            err_pos_along_library.loc[err_pos_along_library["library"] == lib][
                "error_side1_m"
            ].values[0]
            for lib in library_sections
        ]
    )
    # Position error along event axis sorted by event datetime
    err_pos_along_event = res_se.loc[res_se["kind"] == metric]
    err_pos_along_event = np.asarray(
        [
            err_pos_along_event.loc[err_pos_along_event["library"] == lib][
                "error_side2_m"
            ].values[0]
            for lib in library_sections
        ]
    )
    # Mean error
    err_pos_along_library_mean = np.mean(err_pos_along_library)
    err_pos_along_event_mean = np.mean(err_pos_along_event)
    print(f"Mean err along library {err_pos_along_library_mean} m")
    print(f"Mean err along event {err_pos_along_event_mean} m")

    # Mean pos error without oultiers (we can use same idx_no_outliers since both arrays are sorted in same order)
    err_pos_along_library_mean_no_outliers = np.mean(
        err_pos_along_library[idx_no_outliers]
    )
    err_pos_along_event_mean_no_outliers = np.mean(err_pos_along_event[idx_no_outliers])
    print(
        f"Mean err along library (no outliers) {err_pos_along_library_mean_no_outliers} m"
    )
    print(
        f"Mean err along event (no outliers) {err_pos_along_event_mean_no_outliers} m"
    )

    # Plot position errors
    fig, axs = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    axs[0].plot(
        library_sections,
        err_time_along_lib_s_arr,
        label="Along library",
        marker="o",
        color=color(0),
    )
    axs[0].axhline(
        err_time_along_lib_s_mean,
        label=rf"$< \epsilon_t > = {{{err_time_along_lib_s_mean:.1f}}}$ s, $< \epsilon_r > = {{{err_pos_along_library_mean:.1f}}}$ m,",
        color=color(0),
        linestyle="--",
    )
    axs[0].axhline(
        err_time_along_lib_s_mean_no_outliers,
        label=rf"$< \epsilon_t > = {{{err_time_along_lib_s_mean_no_outliers:.1f}}}$ s, $< \epsilon_r > = {{{err_pos_along_library_mean_no_outliers:.1f}}}$ m (no outliers, th = {err_time_outliers_th_s:.1f} s)",
        color=color(0),
        linestyle="-.",
    )
    axs[1].plot(
        library_sections,
        err_time_along_event_s_arr,
        label="Along event",
        marker="o",
        color=color(1),
    )
    axs[1].axhline(
        err_time_along_event_s_mean,
        label=rf"$< \epsilon_t > = {{{err_time_along_event_s_mean:.1f}}}$ s, $< \epsilon_r > = {{{err_pos_along_event_mean:.1f}}}$ m",
        color=color(1),
        linestyle="--",
    )
    axs[1].axhline(
        err_time_along_event_s_mean_no_outliers,
        label=rf"$< \epsilon_t > = {{{err_time_along_event_s_mean_no_outliers:.1f}}}$ s, $< \epsilon_r > = {{{err_pos_along_event_mean_no_outliers:.1f}}}$ m (no outliers, th = {err_time_outliers_th_s:.1f} s)",
        color=color(1),
        linestyle="-.",
    )
    fig.supylabel("Time to target [s]")
    fig.supxlabel("Library section")
    axs[0].legend()
    axs[1].legend()

    fig_err, axs_err = fig, axs

    return fig_amb, axs_amb, fig_err, axs_err


def process_single_event(
    portion,
    portion_event,
    portion_event_mfp,
    df_mfp_res,
    event_id,
    root_img_fav_cases,
    receivers=["obs2"],
    metric="theta_gamma_centered",
    x_dim="library_datetime",
    combination_method="mean_surfaces",
    ambiguity_max_quantile=0.95,
    ambiguity_cmap="Grays_r",
    err_time_outliers_th_s=60,
    save_img=True,
):
    event_img_folder = os.path.join(root_img_fav_cases, f"event_{event_id}")
    os.makedirs(event_img_folder, exist_ok=True)

    # Extract portion for required event_id
    portion_se = extract_single_event(portion_event=portion_event, event_id=event_id)

    # Extract mfp result for required event_id
    portion_mfp_se = extract_single_event(
        portion_event=portion_event_mfp, event_id=event_id
    )

    df_mfp_res_se = get_event_mfp_res(df_mfp_res=df_mfp_res, event_id=event_id)

    # Plot tajectory
    fig, ax = plot_event_traj(portion=portion, portion_event=portion_se)
    # Save
    if save_img:
        fpath = os.path.join(event_img_folder, "event_trajectory.png")
        fig.savefig(fpath)

    # Plot diags
    fig_amb, axs_amb, fig_err, axs_err = diag_all_intersections(
        portion_mfp_se,
        df_mfp_res_se,
        receivers=receivers,
        metric=metric,
        x_dim=x_dim,
        combination_method=combination_method,
        ambiguity_max_quantile=ambiguity_max_quantile,
        ambiguity_cmap=ambiguity_cmap,
        err_time_outliers_th_s=err_time_outliers_th_s,
    )
    # Save
    if save_img:
        rcv_lab = "_".join(receivers)
        fpath = os.path.join(event_img_folder, f"ambiguity_{metric}_{rcv_lab}.png")
        fig_amb.savefig(fpath)
        fpath = os.path.join(event_img_folder, f"loc_error_{metric}_{rcv_lab}.png")
        fig_err.savefig(fpath)


if __name__ == "__main__":
    pass
