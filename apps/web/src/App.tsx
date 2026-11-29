import { useState } from "react";

type Page = "models" | "profiles";

export default function App() {
  const [page, setPage] = useState<Page>("models");

  return (
    <div className="app">
      <header className="header">
        <h1>Predicting substance use from personality</h1>
        <nav className="tabs">
          <button
            className={page === "models" ? "tab active" : "tab"}
            onClick={() => setPage("models")}
          >
            Model performance
          </button>
          <button
            className={page === "profiles" ? "tab active" : "tab"}
            onClick={() => setPage("profiles")}
          >
            Predictive profiles
          </button>
        </nav>
      </header>
      <main>
        {page === "models" ? <p>Model performance page</p> : <p>Profiles page</p>}
      </main>
    </div>
  );
}