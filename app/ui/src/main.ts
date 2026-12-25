import { mount } from "svelte";
// Before the parts: their own styles come after these.
import "./app.css";
import App from "./App.svelte";

mount(App, { target: document.getElementById("app")! });
