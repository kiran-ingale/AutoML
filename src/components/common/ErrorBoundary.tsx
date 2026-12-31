import { Component, ErrorInfo, ReactNode } from "react";

type Props = {
  children: ReactNode;
};

type State = {
  hasError: boolean;
  message: string;
};

export class ErrorBoundary extends Component<Props, State> {
  state: State = {
    hasError: false,
    message: "",
  };

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error.message || "An unexpected interface error occurred.",
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("Adaptive AutoML UI error:", error, info.componentStack);
  }

  private handleReset = () => {
    this.setState({ hasError: false, message: "" });
  };

  render(): ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <main>
        <section className="error-boundary" role="alert">
          <div className="error-boundary-head">
            <svg
              width="28"
              height="28"
              viewBox="0 0 24 24"
              fill="none"
              stroke="#c62f2f"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z" />
              <line x1="12" y1="9" x2="12" y2="13" />
              <line x1="12" y1="17" x2="12.01" y2="17" />
            </svg>
            <h2>Something went wrong</h2>
          </div>
          <p className="alert">{this.state.message}</p>
          <p className="hint">
            You can try recovering the view or reload the page. Your saved server runs are not affected.
          </p>
          <div className="alert-row">
            <button type="button" onClick={this.handleReset}>
              Try again
            </button>
            <button
              type="button"
              className="quiet"
              onClick={() => window.location.reload()}
            >
              Reload page
            </button>
          </div>
        </section>
      </main>
    );
  }
}
