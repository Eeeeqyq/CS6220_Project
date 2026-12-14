// Final Random Forest + feature building, shared by the page and demo/parity_check.mjs.
// Mirrors data_preprocessing.ipynb so a flight typed in the browser gets the same 169 features.

export class Forest {
  constructor(meta, buffer) {
    const n = meta.n_nodes;
    let off = 0;
    this.thr = new Float64Array(buffer, off, n); off += n * 8;
    this.val = new Float64Array(buffer, off, n); off += n * 8;
    this.left = new Int32Array(buffer, off, n); off += n * 4;
    this.right = new Int32Array(buffer, off, n); off += n * 4;
    this.feat = new Int16Array(buffer, off, n);
    this.offsets = meta.tree_offsets;
    this.nTrees = this.offsets.length - 1;
  }

  // Probability of a 15+ minute arrival delay; x is a plain array in model feature order.
  predict(x) {
    // scikit-learn casts inputs to float32 before comparing with the (float64) split thresholds
    const xf = Float32Array.from(x);
    let sum = 0;
    for (let t = 0; t < this.nTrees; t++) {
      const base = this.offsets[t];
      let node = 0;
      while (this.left[base + node] !== -1) {
        node = xf[this.feat[base + node]] <= this.thr[base + node]
          ? this.left[base + node] : this.right[base + node];
      }
      sum += this.val[base + node];
    }
    return sum / this.nTrees;
  }
}

// BTS day of week: Monday = 1 ... Sunday = 7
function btsDayOfWeek(y, m, d) {
  const js = new Date(Date.UTC(y, m - 1, d)).getUTCDay(); // Sunday = 0
  return js === 0 ? 7 : js;
}

function depPeriod(hour) {
  if (hour <= 4) return "Night";
  if (hour <= 10) return "Morning";
  if (hour <= 16) return "Afternoon";
  if (hour <= 20) return "Evening";
  return "Night";
}

// input: {origin, dest, carrier, date "YYYY-MM-DD", dep hhmm, arr hhmm, elapsed, distance,
//         flDelays, flCount, routeDelays, routeCount}
export function buildFeatures(input, meta) {
  const [y, m, d] = input.date.split("-").map(Number);
  const iso = input.date;
  const holiday = meta.holidays.some(([s, e]) => iso >= s && iso <= e) ? 1 : 0;
  const flRate = input.flCount > 0 ? input.flDelays / input.flCount : 0;
  const routeRate = input.routeCount > 0 ? input.routeDelays / input.routeCount : 0;
  const depHour = Math.floor(input.dep / 100);
  const values = {
    YEAR: y, MONTH: m, DAY_OF_MONTH: d, DAY_OF_WEEK: btsDayOfWeek(y, m, d),
    CRS_ELAPSED_TIME: input.elapsed, DISTANCE: input.distance, HOLIDAY_IMPACTED: holiday,
    CARRIER_FL_NUM_DELAYS: input.flDelays, CARRIER_FL_NUM_COUNT: input.flCount,
    CARRIER_ROUTE_DELAYS: input.routeDelays, CARRIER_ROUTE_COUNT: input.routeCount,
    CARRIER_FL_NUM_DELAY_RATE: flRate, CARRIER_ROUTE_DELAY_RATE: routeRate,
    CRS_DEP_HOUR: depHour, CRS_DEP_MINUTE: input.dep % 100,
    CRS_ARR_HOUR: Math.floor(input.arr / 100), CRS_ARR_MINUTE: input.arr % 100,
  };
  values["ORIGIN_" + input.origin] = 1;
  values["DEST_" + input.dest] = 1;          // destinations never seen in training stay all-zero
  values["OP_UNIQUE_CARRIER_" + input.carrier] = 1;
  values["CRS_DEP_PERIOD_" + depPeriod(depHour)] = 1;
  return meta.features.map((f) => values[f] ?? 0);
}
