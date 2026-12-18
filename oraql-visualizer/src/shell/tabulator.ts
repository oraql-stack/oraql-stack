// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* Tabulator with only the modules the tables use, split into its own chunk by table.ts. */
import { EditModule, FilterModule, FormatModule, ResizeColumnsModule, SortModule, Tabulator, TooltipModule } from "tabulator-tables";
import "tabulator-tables/dist/css/tabulator_simple.min.css";

Tabulator.registerModule([EditModule, FilterModule, FormatModule, ResizeColumnsModule, SortModule, TooltipModule]);   // Edit: the header filter inputs
export { Tabulator };
