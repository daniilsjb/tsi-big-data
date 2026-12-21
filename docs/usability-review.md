# Usability Review of the Dashboard

Agents running Claude Code (Opus 5.5) reviewed the analyst dashboard on December 18, 2026. This page lists what they found and what became of each finding.

## Method

Each agent used the running app in a real browser. None of the first three saw the code or the reports of the others.

| Agent                            | Task                                                                       | Findings |
| -------------------------------- | -------------------------------------------------------------------------- | -------: |
| Analyst (A)                      | Work through the queue of one desk, justifying each decision               |       26 |
| Manager and bank engineer (M, E) | Plan the size of the team and audit decisions; connect a system to the API |       26 |
| Designer (D)                     | Check the design, the keyboard, the contrast, and several screen sizes     |       25 |
| Final reviewer (N)               | Repeat the tasks after the fixes, and compare the numbers with the data    |        7 |

Severity follows Nielsen's scale: 4 is a catastrophe, 3 is major, 2 is minor, and 1 is cosmetic.

## Results

| Severity       | Fixed | Partly fixed or documented | Open | Total |
| -------------- | ----: | -------------------------: | ---: | ----: |
| 4, catastrophe |     2 |                          2 |    0 |     4 |
| 3, major       |    14 |                          9 |    0 |    23 |
| 2, minor       |    31 |                          3 |    7 |    41 |
| 1, cosmetic    |     7 |                          2 |    7 |    16 |
| **Total**      |    54 |                         16 |   14 |    84 |

## Findings

### Severity 4

| ID | Finding                                                 | Result                                                      |
| -- | ------------------------------------------------------- | ----------------------------------------------------------- |
| A1 | A changed decision leaves no trace                      | Fixed: the history keeps every step                         |
| M1 | A changed decision leaves no trace                      | Fixed: the history keeps every step                         |
| M2 | Decisions name no person and are deleted by restarts    | Partly: the desk is recorded, and the app explains restarts |
| E1 | A repeated request counts twice and lowers later scores | Documented on the Scoring API page                          |

### Severity 3

| ID | Finding                                                          | Result                                                      |
| -- | ---------------------------------------------------------------- | ----------------------------------------------------------- |
| A2 | The log credits the wrong desk and names no person               | Partly: the desk is right, but a sign-in is missing         |
| A3 | "Check another payment between them" omits the alert's payment   | Fixed: the link and the answer say what is checked          |
| A4 | The app always opens on desk 1                                   | Fixed: the browser remembers the desk                       |
| A5 | The drawing leaves out payments without saying so                | Fixed: a line names what is not drawn                       |
| A6 | "Low risk" and "Strong lead" stand on the same alert             | Partly: both stay, but the queue follows the risk alone     |
| A7 | An analyst cannot hand in a shift                                | Partly: filter by desk and export, but no summary to print  |
| A8 | Only the About page says that decisions are not kept             | Partly: Decisions says it too, but storage is not permanent |
| M3 | The plan compares payments of two days with alerts of one        | Fixed: both are per day                                     |
| M4 | One card suggests hiring, and another says that it does not help | Fixed: both cards explain the effect of more capacity       |
| M5 | Coverage does not say that its number is from simulated data     | Fixed: a line under the number                              |
| M6 | The plan hides the price of a higher workload                    | Fixed: it shows the minutes for each alert                  |
| E2 | The service refuses some payments without documented limits      | Documented on the Scoring API page                          |
| E3 | A payment that arrives late is not scored                        | Documented on the Scoring API page                          |
| E4 | Alerts of the service do not reach the analysts                  | Documented on the Scoring API page                          |
| E5 | An earlier time is replaced without a message                    | Fixed: it stays, with an error                              |
| E6 | A wrong account ID gets a normal score                           | Documented on the Scoring API page                          |
| E7 | The service has no sign-in                                       | Documented on the Scoring API page                          |
| D1 | The advice on hiring contradicts the planner                     | Fixed, with M4                                              |
| D2 | Payment check keeps the old answer beside a changed form         | Fixed: it answers again after every change                  |
| D3 | The reason menu opens without the keyboard focus                 | Fixed                                                       |
| D4 | The shortcuts with single keys cannot be turned off              | Fixed: a switch on the About page                           |
| D5 | The focus ring is hard to see in the light sidebar               | Fixed                                                       |
| N1 | The line on payments that are not drawn is incomplete            | Fixed, with a test                                          |

### Severity 2

| ID  | Finding                                                           | Result                                               |
| --- | ----------------------------------------------------------------- | ---------------------------------------------------- |
| A9  | After a note, the number keys write into the note                 | Fixed                                                |
| A10 | The note box is hard to write in                                  | Fixed                                                |
| A11 | Esc deletes the note                                              | Fixed                                                |
| A12 | A long note covers the case                                       | Fixed                                                |
| A13 | The search covers one day and does not say so                     | Fixed                                                |
| A14 | "What stands out" can start with something irrelevant             | Fixed, with N3                                       |
| A15 | Some statements do not fit their facts                            | Fixed                                                |
| A16 | Esc stops closing the account panel                               | Fixed                                                |
| A17 | Payment check rejects a correct account ID                        | Fixed                                                |
| A18 | Payment check keeps the old answer beside a changed form          | Fixed, with D2                                       |
| A19 | The Capacity page seems to contradict itself                      | Fixed, with M4                                       |
| A20 | The figures of an account have no period                          | Fixed                                                |
| A21 | The message after a decision covers the next alert                | Open                                                 |
| M7  | Coverage gives no amounts of money                                | Open                                                 |
| M8  | No page shows how far the team is today                           | Fixed                                                |
| M9  | Decisions shows neither the alert ID nor the date                 | Fixed                                                |
| M10 | "42%, about 1 in 2" is rounded too far                            | Fixed                                                |
| E8  | The open calendar covers the Check button                         | Fixed: the page has no button any more               |
| E9  | The app overstates which payments the service knows               | Fixed                                                |
| E10 | The payment check accepts a payment that the service refuses      | Open: a hypothetical payment may be later on purpose |
| E11 | The answers of the service need an explanation                    | Fixed                                                |
| E12 | Nothing says which time zone to send                              | Documented on the Scoring API page                   |
| E13 | The API reference is blank without internet access                | Documented: the page gives a hint                    |
| D6  | Only color says whether a reason raised or lowered the risk       | Fixed                                                |
| D7  | The list and the details count linked alerts differently          | Fixed                                                |
| D8  | The account panel shows two totals of payments                    | Fixed                                                |
| D9  | Orange and blue change their meaning between pages                | Open                                                 |
| D10 | Several charts give screen readers no values                      | Fixed                                                |
| D11 | Errors in Payment check appear far from the field                 | Open                                                 |
| D12 | Zooming in covers buttons and cuts off the queue                  | Partly: the queue still scrolls sideways at 320 px   |
| D13 | Controls and charts disappear in high contrast mode               | Fixed                                                |
| D14 | Several graphics are too faint                                    | Fixed                                                |
| D15 | On laptops, the reasons for an alert are below the fold           | Open                                                 |
| D16 | At 1280 px, the decision bar hides its keys                       | Open                                                 |
| D17 | The keyboard path to the decision has 50 needless stops           | Fixed                                                |
| D18 | All pages have the same browser title                             | Fixed                                                |
| D19 | The map does not label its middle boxes                           | Fixed                                                |
| N2  | The legend of the map does not say which payments each side shows | Fixed                                                |
| N3  | The line on incoming money names sums far above the amount        | Fixed                                                |
| N4  | A reload forgets the switch for single keys                       | Fixed                                                |
| N5  | A desk does not see what others decided about its alerts          | Fixed                                                |

### Severity 1

| ID  | Finding                                                       | Result                     |
| --- | ------------------------------------------------------------- | -------------------------- |
| A22 | One account shows two counts of payments                      | Fixed                      |
| A23 | Messages after a decision are too brief                       | Fixed                      |
| A24 | A reload loses the open alert                                 | Open                       |
| A25 | The calendar covers the Check button                          | Fixed, with E8             |
| A26 | The decision for a whole group is easy to miss                | Open                       |
| M11 | Two statements about the numbers are not accurate             | Fixed                      |
| E14 | The number of known accounts lags behind                      | Open                       |
| E15 | Small flaws in the payment check                              | Fixed                      |
| D20 | Very fast presses of J are lost                               | Open                       |
| D21 | Nothing says that Z still undoes a decision                   | Open                       |
| D22 | The reason menu covers the evidence                           | Open                       |
| D23 | Two labels do not fit their place                             | Fixed                      |
| D24 | The scheme drawings do not show the direction of the money    | Open                       |
| D25 | The same things have different names                          | Partly                     |
| N6  | Steps within one second are out of order; scrolling at 320 px | Partly: the first is fixed |
| N7  | The headline of an alert breaks badly at 1200 px              | Fixed                      |
