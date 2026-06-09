# Feature Specification: Airfare Prediction System

**Feature Branch**: `001-airfare-ml-system`

**Created**: 2026-06-09

**Status**: Draft

**Input**: User description: "Sistema de previsão de preço de passagens aéreas e recomendação de melhor janela de compra"

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Get Price Estimate (Priority: P1)

A traveler wants to know if a specific airfare is fairly priced. They provide
route details (origin, destination, flight month, airline, number of segments,
purchase window) and receive an estimated price with a confidence range.

**Why this priority**: Price estimation is the core value proposition — all
other features depend on the prediction capability.

**Independent Test**: Can be tested by submitting any valid route and verifying
that a numeric price estimate and confidence range are returned without errors.

**Acceptance Scenarios**:

1. **Given** a valid flight route with origin, destination, month, airline,
   segments, and purchase window, **When** the user requests a price estimate,
   **Then** the system returns an estimated price and a confidence interval.
2. **Given** invalid or missing input fields, **When** the user requests a
   price estimate, **Then** the system returns a clear error message
   identifying the invalid fields.
3. **Given** a route with no historical data in the dataset, **When** the user
   requests a price estimate, **Then** the system returns a graceful message
   indicating insufficient data for that route.

---

### User Story 2 - Get Purchase Window Recommendation (Priority: P2)

A traveler wants to know the best time to buy tickets for a specific route.
The system compares different purchase windows for the same itinerary and
recommends the most advantageous one, along with estimated savings.

**Why this priority**: The purchase recommendation directly addresses the core
user problem — deciding whether to buy now or wait — and differentiates the
product from a simple price predictor.

**Independent Test**: Can be tested by submitting a route without specifying a
purchase window and verifying that a recommended window, estimated savings,
and explanatory message are returned.

**Acceptance Scenarios**:

1. **Given** a flight route with origin, destination, month, airline, and
   segments, **When** the user requests a recommendation, **Then** the system
   returns the best purchase window, estimated price for that window, and
   savings compared to the worst window.
2. **Given** the user also provides a specific purchase window, **When** the
   user requests a recommendation, **Then** the system compares that window
   against alternatives and recommends the best one with savings relative to
   the user's current window.
3. **Given** all purchase windows show similar prices for a route, **When**
   the user requests a recommendation, **Then** the system indicates that
   window choice has minimal impact and any window is reasonable.

---

### User Story 3 - Developer Validates Model Performance (Priority: P3)

A data scientist trains and evaluates prediction models, comparing multiple
algorithms to select the best performer before deploying.

**Why this priority**: Model training and evaluation are prerequisites for the
end-user features, but the end-user does not interact with this step directly.

**Independent Test**: Can be tested by running the training pipeline end-to-end
and verifying that metrics are generated and a trained model artifact is
produced.

**Acceptance Scenarios**:

1. **Given** the cleaned dataset, **When** the training pipeline runs,
   **Then** at least three models are trained and compared.
2. **Given** trained models, **When** evaluation completes, **Then** MAE,
   RMSE, R², and MAPE metrics are reported for each model.
3. **Given** evaluation results, **When** the best model is selected, **Then**
   it is persisted and available for the prediction API to load.

---

### Edge Cases

- What happens when an airport code is not found in the training data?
- How does the system handle zero-coupon (direct flight) vs multi-segment
  itineraries?
- How does the system respond when the model file is missing or corrupted?
- What happens when all features are provided but TotalAmt prediction falls
  outside expected bounds (e.g., negative price)?
- How does the system behave under concurrent prediction requests?

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST accept flight route parameters (origin, destination,
  flight month, airline, segment count, purchase window) and return an
  estimated ticket price.
- **FR-002**: System MUST return a confidence range alongside every price
  estimate, indicating the expected variability of the prediction.
- **FR-003**: System MUST compare prices across different purchase windows for
  a given route and identify the window with the lowest estimated price.
- **FR-004**: System MUST quantify estimated savings when recommending a
  purchase window, expressed as the difference between the current/reference
  window and the best window.
- **FR-005**: System MUST provide a natural-language explanation of the
  recommendation (e.g., "Buy 21+ days before departure to save up to 15%").
- **FR-006**: System MUST validate that a trained model is available before
  accepting prediction requests, returning an error if no model is loaded.
- **FR-007**: System MUST validate all input fields and return descriptive
  error messages for missing, invalid, or out-of-range values.
- **FR-008**: System MUST support at least three regression algorithms for
  model training, with automated comparison and selection of the best
  performer.
- **FR-009**: System MUST produce evaluation metrics (MAE, RMSE, R², MAPE)
  for every trained model and persist the results.
- **FR-010**: System MUST persist the selected model and its preprocessor so
  they can be loaded by the prediction service without retraining.
- **FR-011**: System MUST expose a health-check endpoint that confirms all
  services are operational.

### Key Entities *(include if feature involves data)*

- **FlightRoute**: Origin airport/city and destination airport/city defining a
  unique itinerary. Key attributes: origin airport, destination airport,
  origin city market ID, destination city market ID.
- **FlightSchedule**: Temporal attributes of the flight — report year/month
  and scheduled flight year/month.
- **Airline**: Marketing carrier code identifying the airline operating the
  ticket.
- **ItinerarySegment**: Number of flight segments (coupons) in the itinerary,
  indicating direct vs connecting flights.
- **PurchaseWindow**: The period before departure when the ticket was
  purchased (PurWinGrp), used for recommending the optimal buying time.
- **Price**: The target variable (TotalAmt) representing the total ticket
  price paid.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A user can submit itinerary details and receive a price estimate
  in under 5 seconds, with at least 95% of requests completing successfully.
- **SC-002**: The best-performing model explains at least 70% of price
  variance (R² >= 0.70) on a held-out test set.
- **SC-003**: The recommendation function correctly identifies the purchase
  window with the lowest mean price for at least 90% of tested routes.
- **SC-004**: All system components start and become operational with a single
  invocation command, without manual configuration steps.
- **SC-005**: The interface enables a user with no technical background to
  obtain a price estimate and recommendation in under 1 minute from first
  interaction.

## Assumptions

- The cleaned dataset (`df_2025_clean.parquet`) is available and contains all
  required columns with consistent formatting.
- Users have a modern web browser and internet connectivity to access the
  web interface.
- The system runs on a single machine for demonstration purposes — no
  distributed deployment or load balancing is required for v1.
- Price estimates use historical patterns and do not account for real-time
  events (e.g., flash sales, fuel price spikes, natural disasters).
- Confidence ranges use prediction intervals derived from model residuals.
- The explanatory message is returned in Portuguese, matching the target
  evaluation audience.
- No user authentication is required — the system is open-access for v1.
